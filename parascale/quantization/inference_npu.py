# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Explicit Ascend W8A16 execution of canonical reference INT8 artifacts.

Runtime packing is not a deployment format or a performance qualification.
Persist the canonical reference artifact and prepare it again after loading.
"""

import copy
import importlib

import torch

from .observers import TensorStateModule


def _native_op():
    try:
        return torch.ops.npu.npu_weight_quant_batchmatmul.default
    except AttributeError as exc:
        raise RuntimeError("NPU runtime lacks npu_weight_quant_batchmatmul") from exc


def _load_runtime(device):
    if torch.__version__.split("+")[0] != "2.7.1":
        raise RuntimeError("npu_int8 requires torch 2.7.1 / torch_npu 2.7.1.post4")
    try:
        extension = importlib.import_module("torch_npu")
    except ImportError as exc:
        raise RuntimeError("npu_int8 requires torch_npu 2.7.1.post4") from exc
    if extension.__version__.split("+")[0] != "2.7.1.post4":
        raise RuntimeError("npu_int8 requires torch_npu 2.7.1.post4")
    if not torch.npu.is_available():
        raise RuntimeError("npu_int8 requires an available NPU")
    name = torch.npu.get_device_name(device)
    if "910B" not in name.upper():
        raise RuntimeError(f"npu_int8 targets Ascend 910B; found {name}")
    _native_op()
    return {"torch_npu_version": extension.__version__, "device_name": name}


def _validate_layer(layer, name):
    from .inference_artifact import _validate_layer as validate_reference

    validate_reference(layer, name)
    if layer.quant_config.scheme != "symmetric":
        raise ValueError(f"{name}: npu_int8 requires symmetric quantization")
    runtime_scale = layer.weight_scale.bfloat16()
    if not torch.isfinite(runtime_scale).all() or (runtime_scale <= 0).any():
        raise ValueError(f"{name}: scale overflow/underflow converting to BF16")
    low, high = torch.aminmax(layer.packed_weight.reshape(layer.weight_shape), dim=1)
    magnitude = torch.maximum(low.float().abs(), high.float().abs()) * runtime_scale.float()
    if not torch.isfinite(magnitude.bfloat16()).all():
        raise ValueError(f"{name}: rounded runtime weights overflow BF16")
    if layer.bias is not None and not torch.isfinite(layer.bias.float()).all():
        raise ValueError(f"{name}: bias overflows FP32")


def _validate_device(model, selected):
    devices = {t.device for t in (*model.parameters(), *model.buffers())}
    if len(devices) != 1 or next(iter(devices)).type != "npu":
        raise ValueError("npu_int8 artifact fusion requires one NPU device")
    if any(p.dtype != torch.bfloat16 for p in model.parameters()) or any(
        layer._weight_dtype.dtype != torch.bfloat16 for layer in selected.values()
    ):
        raise ValueError("Move the reference model to NPU BF16 before artifact fusion")
    return next(iter(devices))


class NpuInt8Linear(TensorStateModule):
    """W8A16 Linear with fixed INT8 codes, FP32 canonical scales/bias, BF16 scales.

    Model casts move buffers but preserve these execution dtypes. The native op
    consumes a transposed ND weight view.
    """

    def __init__(self, source):
        super().__init__()
        self.in_features, self.out_features = source.in_features, source.out_features
        self.register_buffer(
            "packed_weight",
            source.packed_weight.reshape(source.weight_shape).detach().clone().contiguous(),
        )
        self.register_buffer("canonical_scale", source.weight_scale.detach().clone())
        self.register_buffer("antiquant_scale", source.weight_scale.detach().to(torch.bfloat16, copy=True))
        self.register_buffer(
            "bias", source.bias.detach().to(torch.float32, copy=True) if source.bias is not None else None
        )
        self.eval()

    def _apply(self, fn, recurse=True):
        runtime_scale = self.antiquant_scale
        # The base class preserves FP32 buffers. Restore the BF16 cache from its
        # original values as well, avoiding any lossy intermediate model cast.
        super()._apply(fn, recurse)
        self.antiquant_scale = runtime_scale.to(
            device=self.antiquant_scale.device, dtype=torch.bfloat16
        )
        return self

    @property
    def weight(self):
        raise RuntimeError("npu_int8 requires Linear.forward; functional weight access is unsupported")

    def forward(self, inputs):
        if inputs.device.type != "npu" or inputs.device != self.packed_weight.device:
            raise ValueError("npu_int8 inputs and weights must share an NPU device")
        if inputs.dtype != torch.bfloat16 or self.antiquant_scale.dtype != torch.bfloat16:
            raise ValueError("npu_int8 requires BF16 inputs and runtime scales")
        if inputs.ndim < 1 or inputs.shape[-1] != self.in_features:
            raise ValueError("npu_int8 input feature dimension mismatch")
        if (
            self.packed_weight.dtype != torch.int8
            or self.packed_weight.shape != (self.out_features, self.in_features)
            or not self.packed_weight.is_contiguous()
            or self.antiquant_scale.shape != (self.out_features,)
            or self.antiquant_scale.device != inputs.device
            or not self.antiquant_scale.is_contiguous()
            or (self.bias is not None and (
                self.bias.dtype != torch.float32
                or self.bias.shape != (self.out_features,)
                or self.bias.device != inputs.device
            ))
        ):
            raise ValueError("npu_int8 runtime buffer metadata mismatch")
        shape = (*inputs.shape[:-1], self.out_features)
        if not inputs.numel():
            return inputs.new_empty(shape)
        result = _native_op()(
            inputs.reshape(-1, self.in_features).contiguous(),
            self.packed_weight.t(),
            self.antiquant_scale,
            bias=self.bias,
            antiquant_group_size=0,
            inner_precise=0,
        )
        return result.reshape(shape)


def prepare_npu_int8(model, *, inplace=False):
    from .inference_artifact import _select_reference_layers

    selected = _select_reference_layers(model, validate_layer=_validate_layer)
    device = _validate_device(model, selected)
    runtime = _load_runtime(device)
    result = model if inplace else copy.deepcopy(model)
    modules = dict(result.named_modules())
    # Build every replacement before mutating the tree, including inplace mode.
    with torch.no_grad():
        replacements = {name: NpuInt8Linear(modules[name]) for name in selected}
    for name, replacement in replacements.items():
        if name:
            result.set_submodule(name, replacement)
        else:
            result = replacement
    return result, {
        "backend": "npu_int8",
        "execution": "int8_weight_only_fused_bf16",
        "kernel": "npu.npu_weight_quant_batchmatmul",
        "source_format": "parascale.reference_quantization",
        "requantized": False,
        "stored_codes_preserved": True,
        "stored_codes_and_scales_preserved": False,
        "canonical_scales_preserved": True,
        "scale_policy": "canonical_fp32_cached_bf16",
        "bias_policy": "canonical_bias_cast_to_fp32",
        "weight_layout": "contiguous_NK_transposed_view_KN",
        "converted_layers": list(selected),
        "packed_weight_bytes": sum(t.numel() * t.element_size() for layer in replacements.values() for t in layer.buffers()),
        "torch_version": torch.__version__,
        **runtime,
        "performance_validated": False,
    }

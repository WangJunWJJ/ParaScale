# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""NPU artifact admission and packing contracts; hardware numerics are separate."""

import copy
import importlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from parascale.quantization import QuantizationConfig, QuantizedLinear
from parascale.quantization.inference_artifact import prepare_quantized_inference_model


def _adapter():
    return importlib.import_module("parascale.quantization.inference_npu")


def _reference(bias=True, nested=False):
    layer = QuantizedLinear(128, 64, bias, QuantizationConfig(bits=8)).eval()
    codes = (torch.arange(128 * 64).reshape(64, 128) % 255 - 127).to(torch.int8)
    layer.set_quantized_weight(codes, torch.full((64,), 0.012345), torch.zeros(64, dtype=torch.int32))
    if bias:
        layer.bias.fill_(0.123456)
    layer.bfloat16()
    return nn.Sequential(layer).eval() if nested else layer


def test_public_backend_defaults_and_lazy_import():
    code = """
import inspect, sys
from parascale.quantization import prepare_quantized_inference_model as prepare
assert inspect.signature(prepare).parameters['backend'].default == 'gemlite_int8'
assert 'parascale.quantization.inference_npu' not in sys.modules
assert 'parascale.quantization.inference_gemlite' not in sys.modules
assert 'torch_npu' not in sys.modules
assert 'gemlite' not in sys.modules
assert 'torchao' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True,
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )
    assert result.returncode == 0, result.stderr


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="backend"):
        prepare_quantized_inference_model(_reference(), backend="unknown")


def test_cpu_rejected_without_loading_native_runtime_or_mutation(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_load_runtime", lambda device: pytest.fail("runtime loaded"))
    model = _reference(nested=True)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="one NPU"):
        prepare_quantized_inference_model(model, backend="npu_int8", inplace=True)
    assert type(model[0]) is QuantizedLinear
    for key, value in before.items():
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize("change", ["asymmetric", "underflow", "overflow", "zero", "hook", "alias"])
def test_npu_rejects_invalid_artifacts_before_runtime(change, monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_load_runtime", lambda device: pytest.fail("runtime loaded"))
    model = _reference(nested=True)
    if change == "asymmetric":
        model[0].quant_config.scheme = "asymmetric"
    elif change == "underflow":
        model[0].weight_scale.fill_(torch.finfo(torch.float32).tiny / 1024)
    elif change == "overflow":
        model[0].weight_scale.fill_(torch.finfo(torch.float32).max)
    elif change == "zero":
        model[0].weight_zero_point[0] = 1
    elif change == "hook":
        model[0].register_forward_hook(lambda *args: None)
    else:
        model.add_module("alias", model[0])
    with pytest.raises(ValueError, match="symmetric|BF16|zero-point|hooks|shared"):
        prepare_quantized_inference_model(model, backend="npu_int8", inplace=True)
    assert type(model[0]) is QuantizedLinear


@pytest.mark.parametrize("bias", [False, True])
def test_packing_keeps_codes_and_reports_runtime_scale_rounding(bias):
    source = _reference(bias=bias)
    packed = _adapter().NpuInt8Linear(source)
    assert not list(packed.parameters())
    torch.testing.assert_close(packed.packed_weight, source.packed_weight.reshape(64, 128), rtol=0, atol=0)
    torch.testing.assert_close(packed.canonical_scale, source.weight_scale, rtol=0, atol=0)
    torch.testing.assert_close(packed.antiquant_scale, source.weight_scale.bfloat16(), rtol=0, atol=0)
    assert packed.packed_weight.data_ptr() != source.packed_weight.data_ptr()
    assert packed.canonical_scale.data_ptr() != source.weight_scale.data_ptr()
    assert packed.antiquant_scale.dtype == torch.bfloat16
    if bias:
        assert packed.bias.dtype == torch.float32
        torch.testing.assert_close(packed.bias, source.bias, rtol=0, atol=0)
        assert packed.bias.data_ptr() != source.bias.data_ptr()
    with pytest.raises(RuntimeError, match="functional weight"):
        _ = packed.weight


@pytest.mark.parametrize("code", [127, -127])
def test_runtime_rounded_weight_overflow_rejected_before_mutation(code, monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_load_runtime", lambda device: pytest.fail("runtime loaded"))
    model = _reference(nested=True)
    source = model[0]
    source.packed_weight.zero_()
    source.packed_weight.reshape(64, 128)[0, 0] = code
    # The canonical magnitude rounds to finite BF16; rounding the scale first
    # crosses the BF16 overflow boundary for these actual stored codes.
    source.weight_scale[0] = 2.6689e36
    canonical = (source.weight_scale[0] * abs(code)).bfloat16()
    runtime = (source.weight_scale[0].bfloat16().float() * abs(code)).bfloat16()
    assert torch.isfinite(canonical)
    assert not torch.isfinite(runtime)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="rounded.*BF16|BF16.*rounded"):
        prepare_quantized_inference_model(model, backend="npu_int8", inplace=True)
    assert model[0] is source
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


def test_runtime_bounds_use_actual_codes_per_channel():
    source = _reference(bias=False)
    source.packed_weight.zero_()
    source.packed_weight.reshape(64, 128)[0, 0] = 126
    source.packed_weight.reshape(64, 128)[1, 0] = -128
    source.weight_scale[0] = 2.6689e36
    # A global code maximum or fixed INT8 bound would incorrectly reject row 0.
    _adapter()._validate_layer(source, "test")


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_runtime_buffer_dtype_policy_survives_model_casts(bias, nested):
    source = _reference(bias=bias)
    source.weight_scale[0] = 1e10
    if bias:
        source.bias[0] = 1e10
    packed = _adapter().NpuInt8Linear(source)
    model = nn.Sequential(packed) if nested else packed
    before = copy.deepcopy(packed.state_dict())
    for cast in (lambda m: m.float(), lambda m: m.bfloat16(), lambda m: m.half(),
                 lambda m: m.double(), lambda m: m.to(device="cpu", dtype=torch.bfloat16)):
        assert cast(model) is model
        assert packed.canonical_scale.dtype == torch.float32
        assert packed.antiquant_scale.dtype == torch.bfloat16
        assert packed.packed_weight.dtype == torch.int8
        assert packed.bias is None or packed.bias.dtype == torch.float32
        for key, value in before.items():
            torch.testing.assert_close(packed.state_dict()[key], value, rtol=0, atol=0)


def test_runtime_version_and_operator_contract(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(torch, "__version__", "2.7.1")
    fake = SimpleNamespace(__version__="2.7.1.post4")
    monkeypatch.setitem(sys.modules, "torch_npu", fake)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: True, get_device_name=lambda d: "Ascend910B4"), raising=False)
    monkeypatch.setattr(adapter, "_native_op", lambda: lambda *a, **kw: None)
    assert adapter._load_runtime("npu:0")["torch_npu_version"] == "2.7.1.post4"
    fake.__version__ = "2.8.0"
    with pytest.raises(RuntimeError, match="2.7.1.post4"):
        adapter._load_runtime("npu:0")
    fake.__version__ = "2.7.1.post4"
    monkeypatch.setattr(torch, "__version__", "2.8.0")
    with pytest.raises(RuntimeError, match="2.7.1"):
        adapter._load_runtime("npu:0")


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_conversion_structure_and_honest_report(nested, inplace, monkeypatch):
    adapter = _adapter()
    # CPU stand-in tests orchestration only, not device admission or execution.
    monkeypatch.setattr(adapter, "_validate_device", lambda model, selected: "cpu")
    monkeypatch.setattr(adapter, "_load_runtime", lambda device: {"torch_npu_version": "test"})
    model = _reference(nested=nested)
    fused, report = prepare_quantized_inference_model(model, backend="npu_int8", inplace=inplace)
    assert isinstance(fused[0] if nested else fused, adapter.NpuInt8Linear)
    if not inplace:
        assert type(model[0] if nested else model) is QuantizedLinear
    assert report["backend"] == "npu_int8"
    assert report["stored_codes_preserved"] is True
    assert report["stored_codes_and_scales_preserved"] is False
    assert report["scale_policy"] == "canonical_fp32_cached_bf16"
    assert report["performance_validated"] is False
    assert report["converted_layers"] == (["0"] if nested else [""])


def test_runtime_failure_precedes_inplace_replacement(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_validate_device", lambda model, selected: "cpu")

    def unavailable(device):
        raise RuntimeError("unsupported runtime")

    monkeypatch.setattr(adapter, "_load_runtime", unavailable)
    model = _reference(nested=True)
    original = model[0]
    with pytest.raises(RuntimeError, match="unsupported runtime"):
        prepare_quantized_inference_model(model, backend="npu_int8", inplace=True)
    assert model[0] is original


def test_all_packing_finishes_before_inplace_replacement(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_validate_device", lambda model, selected: "cpu")
    monkeypatch.setattr(adapter, "_load_runtime", lambda device: {})
    model = nn.Sequential(_reference(), _reference()).eval()
    originals = list(model)
    real_class = adapter.NpuInt8Linear
    calls = []

    def fail_second(source):
        calls.append(source)
        if len(calls) == 2:
            raise RuntimeError("packing allocation failure")
        return real_class(source)

    monkeypatch.setattr(adapter, "NpuInt8Linear", fail_second)
    with pytest.raises(RuntimeError, match="packing allocation"):
        prepare_quantized_inference_model(model, backend="npu_int8", inplace=True)
    assert list(model) == originals


def test_forward_has_no_host_scalar_reads_or_weight_reconstruction():
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(_adapter().NpuInt8Linear.forward)))
    forbidden = {"item", "cpu", "numpy", "tolist", "dequantized_weight", "synchronize"}
    assert not any(isinstance(node, ast.Attribute) and node.attr in forbidden for node in ast.walk(tree))


def test_missing_native_operator_has_actionable_error(monkeypatch):
    monkeypatch.setattr(torch.ops, "npu", SimpleNamespace())
    with pytest.raises(RuntimeError, match="npu_weight_quant_batchmatmul"):
        _adapter()._native_op()


@pytest.fixture
def real_npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires a real NPU")
    if torch.npu.device_count() != 1:
        pytest.fail("isolate one NPU with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    _adapter()._load_runtime(torch.device("npu:0"))
    yield torch.device("npu:0")
    torch.npu.synchronize()


@pytest.mark.parametrize("bias", [False, True])
def test_real_npu_native_dispatch_and_numerics(real_npu, bias, monkeypatch):
    adapter = _adapter()
    source = _reference(bias=bias).to(real_npu)
    fused, _ = prepare_quantized_inference_model(source, backend="npu_int8")
    op = adapter._native_op()
    calls = []

    def tracked(x, weight, scale, **kwargs):
        assert x.device.type == "npu" and x.dtype == torch.bfloat16
        assert weight.shape == (128, 64) and weight.stride() == (1, 128)
        assert weight.dtype == torch.int8 and scale.dtype == torch.bfloat16
        assert kwargs["bias"] is None or kwargs["bias"].dtype == torch.float32
        calls.append(x.shape)
        return op(x, weight, scale, **kwargs)

    monkeypatch.setattr(adapter, "_native_op", lambda: tracked)
    monkeypatch.setattr(QuantizedLinear, "dequantized_weight", lambda *args: pytest.fail("float reconstruction"))
    dense = (fused.packed_weight.float() * fused.antiquant_scale.float()[:, None]).bfloat16()
    with torch.inference_mode():
        for shape in [(128,), (1, 128), (4, 128), (2, 3, 128)]:
            x = torch.randn(*shape, device=real_npu, dtype=torch.bfloat16)
            actual = fused(x)
            expected = nn.functional.linear(x.float(), dense.float(), fused.bias).bfloat16()
            relative = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
            assert relative.item() < 0.02
        assert fused(torch.empty(0, 128, device=real_npu, dtype=torch.bfloat16)).shape == (0, 64)
    assert len(calls) == 4
    torch.npu.synchronize()


@pytest.mark.parametrize("mode", ["ptq", "qat"])
def test_real_npu_canonical_artifact_reloads_in_fresh_process(real_npu, tmp_path, mode):
    from parascale.quantization import (
        PostTrainingQuantization,
        QuantizationAwareTraining,
    )

    torch.manual_seed(19)
    source = nn.Linear(128, 64).to(real_npu).eval()
    controller_type = PostTrainingQuantization if mode == "ptq" else QuantizationAwareTraining
    controller = controller_type(source, QuantizationConfig(mode=mode, bits=8))
    prepared = controller.prepare()
    inputs = torch.randn(4, 128, device=real_npu)
    if mode == "ptq":
        controller.calibrate([inputs])
    else:
        optimizer = torch.optim.SGD(prepared.parameters(), lr=0.01)
        before = prepared.weight.detach().clone()
        prepared(inputs).square().mean().backward()
        assert prepared.weight.grad.abs().sum().item() > 0
        optimizer.step()
        assert not torch.equal(before, prepared.weight)
        controller.freeze_observer()
    reference = controller.convert()
    artifact = tmp_path / "canonical.pt"
    # Export the canonical dtype before preparing a device-specific runtime.
    controller.export(artifact)
    reference = reference.eval().bfloat16()
    fused, _ = prepare_quantized_inference_model(reference, backend="npu_int8")
    with torch.inference_mode():
        expected = fused(inputs.bfloat16()).cpu()
    torch.save({"inputs": inputs.bfloat16().cpu(), "expected": expected}, tmp_path / "case.pt")
    code = r'''
import json, pathlib, sys, torch, torch_npu
from parascale.quantization import load_quantized_model, prepare_quantized_inference_model
root = pathlib.Path(sys.argv[1])
torch.npu.set_device(0)
case = torch.load(root / "case.pt", weights_only=True)
# Only the architecture, canonical artifact and input fixture are available.
reference, config, _ = load_quantized_model(root / "canonical.pt", torch.nn.Linear(128, 64))
model, report = prepare_quantized_inference_model(
    reference.eval().to(device="npu:0", dtype=torch.bfloat16), backend="npu_int8")
with torch.inference_mode():
    actual = model(case["inputs"].to("npu:0")).cpu()
torch.testing.assert_close(actual, case["expected"], rtol=0, atol=0)
torch.npu.synchronize()
print(json.dumps({"mode": config.mode, "backend": report["backend"], "device": "npu:0"}))
'''
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path)], capture_output=True,
        text=True, timeout=180, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads(result.stdout.strip().splitlines()[-1])
    assert record == {"mode": mode, "backend": "npu_int8", "device": "npu:0"}

# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Tensor-native NPU fake quantization against CPU native reference kernels."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from parascale.quantization import QuantizationConfig  # noqa: E402
from parascale.quantization.fake_quantize import FakeQuantize  # noqa: E402


def _case(bits, per_channel, scheme, dtype=torch.float32):
    config = QuantizationConfig(bits=bits, per_channel=per_channel, scheme=scheme)
    low, high = config.get_qmin_qmax()
    scale = torch.tensor([0.125, 0.3] if per_channel else [0.3])
    zp = torch.tensor([0, 0] if per_channel else [0], dtype=torch.int32)
    if scheme == "asymmetric":
        zp = torch.tensor([-3, 2] if per_channel else [-3], dtype=torch.int32)
    codes = torch.tensor([low - 2, low - 0.5, low, -1.5, -0.5,
                          0, 0.5, 1.5, high, high + 0.5, high + 2])
    values = (codes - zp.reshape(-1, 1)) * scale.reshape(-1, 1)
    values = values.expand(2, -1)
    values = torch.cat((values, torch.nextafter(values, torch.full_like(values, float("inf"))),
                        torch.nextafter(values, torch.full_like(values, -float("inf")))), dim=1)
    values = values.to(dtype).t().contiguous().t()
    return config, values, scale, zp


def _native(x, scale, zp, config):
    low, high = config.get_qmin_qmax()
    if config.per_channel and x.ndim > 1:
        result = torch.fake_quantize_per_channel_affine(x.float(), scale, zp, 0, low, high)
    else:
        result = torch.fake_quantize_per_tensor_affine(
            x.float(), scale.reshape(()), zp.reshape(()), low, high,
        )
    return result.to(x.dtype)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("scheme", ["symmetric", "asymmetric"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_tensor_native_output_and_mask_match_cpu(bits, per_channel, scheme, dtype):
    from parascale.quantization.fake_quantize_npu import fake_quantize_npu

    config, values, scale, zp = _case(bits, per_channel, scheme, dtype)
    reference = values.detach().requires_grad_()
    inputs = values.detach().requires_grad_()
    expected = _native(reference, scale, zp, config)
    actual = fake_quantize_npu(inputs, scale, zp, *config.get_qmin_qmax(), per_channel=per_channel)
    grad = torch.linspace(-2, 2, values.numel()).reshape(values.shape).to(dtype)
    expected.backward(grad)
    actual.backward(grad)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs.grad, reference.grad, rtol=0, atol=0)


@pytest.mark.parametrize("per_channel", [False, True])
def test_npu_dispatch_does_not_call_native_fake_quant(monkeypatch, per_channel):
    config, values, scale, zp = _case(4, per_channel, "asymmetric")
    expected = _native(values, scale, zp, config)

    def forbidden(*args, **kwargs):
        pytest.fail("NPU dispatch reached native fake quant CPU fallback")

    monkeypatch.setattr(torch, "fake_quantize_per_channel_affine", forbidden)
    monkeypatch.setattr(torch, "fake_quantize_per_tensor_affine", forbidden)
    proxy = SimpleNamespace(device=SimpleNamespace(type="npu"), ndim=values.ndim,
                            dtype=values.dtype, float=lambda: values)
    actual = FakeQuantize(config)._fake_quantize(proxy, scale, zp)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _exceptional_case(scale, zp, config):
    largest = torch.finfo(torch.float32).max
    values = torch.tensor([[float("nan"), float("inf"), -float("inf"),
                            1e30, -1e30, largest, -largest, 2.0 ** 63, -(2.0 ** 63)]])
    values = values.expand(2, -1).clone()
    expected = values.clone()
    low, high = config.get_qmin_qmax()
    # Explicit saturating contract, not a CPU float-to-int conversion oracle.
    expected[:, 3::2] = ((high - zp.float()) * scale).reshape(-1, 1)
    expected[:, 4::2] = ((low - zp.float()) * scale).reshape(-1, 1)
    return values, expected


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("scheme", ["symmetric", "asymmetric"])
def test_nonfinite_propagates_and_finite_overflow_saturates(bits, per_channel, scheme):
    from parascale.quantization.fake_quantize_npu import fake_quantize_npu

    config, _, scale, zp = _case(bits, per_channel, scheme)
    values, expected = _exceptional_case(scale, zp, config)
    inputs = values.detach().requires_grad_()
    actual = fake_quantize_npu(inputs, scale, zp, *config.get_qmin_qmax(), per_channel=per_channel)
    actual.sum().backward()
    assert torch.isnan(actual[:, 0]).all()
    assert torch.isposinf(actual[:, 1]).all()
    assert torch.isneginf(actual[:, 2]).all()
    assert torch.isfinite(actual[:, 3:]).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(inputs.grad, torch.zeros_like(values), rtol=0, atol=0)


def test_tensor_path_has_no_host_scalar_reads_or_native_fake_quant():
    from torch.utils._python_dispatch import TorchDispatchMode

    from parascale.quantization.fake_quantize_npu import fake_quantize_npu

    class Guard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert "_local_scalar_dense" not in str(func)
            assert "fake_quant" not in str(func)
            return func(*args, **(kwargs or {}))

    x = torch.tensor([[-100., 0., 100., float("nan"), float("inf"), 1e30]], requires_grad=True)
    with Guard():
        fake_quantize_npu(x, torch.ones(1), torch.zeros(1, dtype=torch.int32),
                          -8, 7, per_channel=True).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0., 1., 0., 0., 0., 0.]]))


@pytest.mark.parametrize("shape", [(), (7,), (2, 0), (2, 3, 2, 4)])
@pytest.mark.parametrize("per_channel", [False, True])
def test_scalar_empty_and_convolution_shapes(shape, per_channel):
    from parascale.quantization.fake_quantize_npu import fake_quantize_npu

    config = QuantizationConfig(per_channel=per_channel)
    channels = shape[0] if per_channel and len(shape) > 1 else 1
    scale = torch.full((channels,), 0.123)
    zp = torch.full((channels,), -3, dtype=torch.int32)
    values = torch.randn(shape, generator=torch.Generator().manual_seed(31))
    reference, inputs = values.clone().requires_grad_(), values.clone().requires_grad_()
    expected = _native(reference, scale, zp, config)
    actual = fake_quantize_npu(inputs, scale, zp, -128, 127, per_channel=per_channel)
    expected.sum().backward()
    actual.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs.grad, reference.grad, rtol=0, atol=0)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("per_channel", [False, True])
def test_non_npu_dispatch_keeps_native_ops(monkeypatch, device_type, per_channel):
    from parascale.quantization import fake_quantize_npu as npu_module

    config, values, scale, zp = _case(8, per_channel, "symmetric")
    called = []
    name = "fake_quantize_per_channel_affine" if per_channel else "fake_quantize_per_tensor_affine"
    original = getattr(torch, name)

    def native(*args):
        called.append(name)
        return original(*args)

    def forbidden(*args, **kwargs):
        pytest.fail("CPU/CUDA must not dispatch to the NPU implementation")

    monkeypatch.setattr(torch, name, native)
    monkeypatch.setattr(npu_module, "fake_quantize_npu", forbidden)
    proxy = SimpleNamespace(device=SimpleNamespace(type=device_type), ndim=values.ndim,
                            dtype=values.dtype, float=lambda: values)
    FakeQuantize(config)._fake_quantize(proxy, scale, zp)
    assert called == [name]


@pytest.fixture
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires a real NPU")
    if torch.npu.device_count() != 1:
        pytest.fail("isolate exactly one NPU with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    return torch.device("npu:0")


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("scheme", ["symmetric", "asymmetric"])
@pytest.mark.parametrize("case", ["boundaries", "nonfinite"])
def test_real_npu_native_ops_forbidden_finite_parity_and_exceptional_contract(
    npu_device, monkeypatch, bits, per_channel, scheme, case,
):
    config, values, scale, zp = _case(bits, per_channel, scheme)
    if case == "nonfinite":
        values, expected = _exceptional_case(scale, zp, config)
        expected_grad = torch.zeros_like(values)
    else:
        reference = values.detach().requires_grad_()
        expected = _native(reference, scale, zp, config)
        expected.sum().backward()
        expected_grad = reference.grad
    quantizer = FakeQuantize(config).to(npu_device)
    quantizer.scale, quantizer.zero_point = scale.to(npu_device), zp.to(npu_device)
    quantizer.observer.min_val = torch.zeros_like(quantizer.scale)
    quantizer.enable_observer(False)
    inputs = values.to(npu_device).requires_grad_()

    def forbidden(*args, **kwargs):
        pytest.fail("native fake quant must not execute on the NPU path")

    monkeypatch.setattr(torch, "fake_quantize_per_channel_affine", forbidden)
    monkeypatch.setattr(torch, "fake_quantize_per_tensor_affine", forbidden)
    actual = quantizer(inputs)
    actual.sum().backward()
    torch.npu.synchronize()
    assert actual.device == inputs.grad.device == npu_device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(inputs.grad.cpu(), expected_grad, rtol=0, atol=0)

# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Stable extreme qparams without changing ordinary FP32 arithmetic."""

import pytest

torch = pytest.importorskip("torch")

from parascale.quantization.base import QuantizationConfig  # noqa: E402
from parascale.quantization.utils import calculate_scale_zero_point  # noqa: E402


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("per_channel", [False, True])
def test_finite_extreme_asymmetric_ranges_have_finite_qparams(bits, per_channel):
    config = QuantizationConfig(bits=bits, scheme="asymmetric", per_channel=per_channel)
    low = torch.tensor([-3e38, -2e38, -1.3, 0.0])
    high = torch.tensor([3e38, 2e38, 7.1, 0.0])
    if not per_channel:
        low, high = low[0], high[0]
    scale, zp = calculate_scale_zero_point(low, high, config)
    qmin, qmax = config.get_qmin_qmax()
    reference = ((high.double() - low.double()) / (qmax - qmin)).float()
    reference = reference.clamp_min(torch.finfo(torch.float32).eps)
    assert scale.dtype == torch.float32 and zp.dtype == torch.int32
    assert torch.isfinite(scale).all() and (scale > 0).all()
    assert ((zp >= qmin) & (zp <= qmax)).all()
    torch.testing.assert_close(scale, reference, rtol=2e-7, atol=0)
    if per_channel:
        ordinary = ((high[2:] - low[2:]) / (qmax - qmin)).clamp_min(
            torch.finfo(torch.float32).eps
        )
        torch.testing.assert_close(scale[2:], ordinary, rtol=0, atol=0)


@pytest.mark.parametrize("scheme", ["symmetric", "asymmetric"])
@pytest.mark.parametrize("bounds", [(-1e300, 1.0), (-1.0, 1e300)])
def test_ranges_overflowing_fp32_are_rejected(scheme, bounds):
    low, high = (torch.tensor([value], dtype=torch.float64) for value in bounds)
    with pytest.raises(ValueError, match="finite"):
        calculate_scale_zero_point(low, high, QuantizationConfig(scheme=scheme))


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("scheme", ["symmetric", "asymmetric"])
def test_normal_qparams_are_bitwise_unchanged_without_extra_host_reads(bits, scheme):
    from torch.utils._python_dispatch import TorchDispatchMode

    config = QuantizationConfig(bits=bits, scheme=scheme)
    low = torch.tensor([-1.3, -1e-10, 0.0, 2.0, -4.0])
    high = torch.tensor([7.1, 1e-10, 0.0, 3.0, -2.0])
    qmin, qmax = config.get_qmin_qmax()
    included_low, included_high = low.clamp_max(0), high.clamp_min(0)
    eps = torch.finfo(torch.float32).eps
    if scheme == "symmetric":
        expected_scale = torch.maximum(included_low.abs(), included_high.abs()) / qmax
        expected_zp = torch.zeros_like(expected_scale, dtype=torch.int32)
    else:
        expected_scale = ((included_high - included_low) / (qmax - qmin)).clamp_min(eps)
        expected_zp = (qmin - torch.round(included_low / expected_scale)).clamp(qmin, qmax).int()
    expected_scale = expected_scale.clamp_min(eps)

    class Guard(TorchDispatchMode):
        host_reads = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if "_local_scalar_dense" in str(func):
                self.host_reads += 1
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                assert result.dtype != torch.float64
            return result

    with Guard() as guard:
        scale, zp = calculate_scale_zero_point(low, high, config)
    assert guard.host_reads == 3  # Existing two finite checks and range-order check.
    torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
    torch.testing.assert_close(zp, expected_zp, rtol=0, atol=0)


def test_reversed_float64_range_remains_invalid_after_fp32_rounding():
    low = torch.tensor([1.0 + 1e-10], dtype=torch.float64)
    high = torch.tensor([1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="minimum exceeds maximum"):
        calculate_scale_zero_point(low, high, QuantizationConfig())

# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Tensor-only FP32 fake quantization for NPU, with a cached clipping STE mask."""

import torch


class _FakeQuantizeNpu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, zero_point, qmin, qmax, per_channel):
        shape = (-1,) + (1,) * (x.ndim - 1) if per_channel and x.ndim > 1 else ()
        scale = scale.float().reshape(shape)
        zero_point = zero_point.int().float().reshape(shape)
        work = x.float()
        finite = torch.isfinite(work)
        # Native finite-input arithmetic: reciprocal multiply, ties-to-even
        # rounding, then zero point. Float clipping also saturates huge codes
        # without architecture-dependent float-to-int64 conversion behavior.
        codes = torch.round(work * scale.reciprocal()) + zero_point
        mask = finite & (codes >= qmin) & (codes <= qmax)
        ctx.save_for_backward(mask)
        result = (codes.clamp(qmin, qmax) - zero_point) * scale
        # Frozen observers must not turn invalid inputs into finite outputs.
        return torch.where(finite, result, work).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (mask,) = ctx.saved_tensors
        return grad_output * mask, None, None, None, None, None


def fake_quantize_npu(x, scale, zero_point, qmin, qmax, *, per_channel):
    """Apply axis-zero or per-tensor fake quant with fixed, calibrated qparams.

    Operations stay on the input device; CPU execution is supported for parity
    tests. Production dispatch is NPU-only. With finite positive calibrated
    scales, finite inputs use ties-to-even rounding and saturating clipping,
    including codes beyond int64 range or overflowing FP32. NaN and signed
    infinities propagate unchanged so downstream finite checks can reject them;
    non-finite and clipped inputs have a zero STE mask. This deliberately does
    not emulate native platform-dependent invalid float-to-integer casts.
    ARM CPU can convert NaN to a valid zero code with nonzero STE, whereas x86
    can convert it to INT64_MIN. Neither behavior is a portable NaN contract.
    Scale/zero-point gradients are intentionally not computed.
    """
    return _FakeQuantizeNpu.apply(x, scale, zero_point, qmin, qmax, per_channel)

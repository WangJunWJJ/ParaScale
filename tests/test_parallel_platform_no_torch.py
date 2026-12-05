# -*- coding: utf-8 -*-
# @Time : 2026/11/30 下午8:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Bounded accelerator admission for stage execution."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest


def validate(
    monkeypatch,
    *,
    device="npu",
    backend="hccl",
    version="2.7.1+cpu",
    plugin="2.7.1.post4",
    layout=(1, 2, 1),
    precision="fp32",
):
    from parascale.parallel.platform import validate_stage_platform

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__version__=plugin))
    return validate_stage_platform(
        SimpleNamespace(__version__=version),
        SimpleNamespace(type=device),
        backend,
        SimpleNamespace(dp_size=layout[0], tp_size=layout[1], pp_size=layout[2]),
        precision,
    )


@pytest.mark.parametrize(
    "layout",
    [
        (1, 1, 1),
        (2, 1, 1),
        (4, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
        (2, 2, 1),
        (2, 1, 2),
        (1, 2, 2),
        (2, 2, 2),
    ],
)
def test_npu_parallel_admission(monkeypatch, layout):
    validate(monkeypatch, layout=layout)


def test_cuda_admission_unchanged(monkeypatch):
    validate(monkeypatch, device="cuda", backend="nccl", version="2.9.1+cu128")


@pytest.mark.parametrize(
    "changes",
    [
        {"device": "cpu"},
        {"backend": "nccl"},
        {"version": "2.9.1"},
        {"plugin": "2.7.1"},
        {"precision": "bf16"},
        {"precision": "fp16"},
        {"layout": (1, 4, 1)},
        {"layout": (8, 1, 1)},
        {"layout": (1, 1, 4)},
        {"device": "cuda", "backend": "nccl", "version": "2.7.1"},
    ],
)
def test_unqualified_combinations_rejected(monkeypatch, changes):
    with pytest.raises((ValueError, RuntimeError)):
        validate(monkeypatch, **changes)


def test_exact_tp_paths_apply_once_to_intended_modules(monkeypatch):
    from parascale.parallel.platform import parallelize_stage_module

    leaves = {name: object() for name in ("0.0", "0.2", "1.0", "1.2")}
    plan = {name: object() for name in leaves}
    mesh = object()
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "torch.distributed.tensor.parallel",
        SimpleNamespace(parallelize_module=lambda *args: calls.append(args)),
    )
    parallelize_stage_module(
        SimpleNamespace(get_submodule=leaves.__getitem__), mesh, plan
    )
    assert calls == [(leaves[name], mesh, style) for name, style in plan.items()]


@pytest.mark.parametrize(
    "kind,devices,backend",
    [
        ("cpu", [], "cuda"),
        ("cuda", [2], "cuda"),
        ("npu", [2], "npu"),
    ],
)
def test_stage_rng_context_selects_only_current_accelerator(
    monkeypatch, kind, devices, backend
):
    from parascale.parallel.platform import stage_rng_context

    calls = []
    context = nullcontext()

    def fork_rng(**kwargs):
        calls.append(kwargs)
        return context

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(random=SimpleNamespace(fork_rng=fork_rng))
    )
    import parascale.parallel.platform as platform

    monkeypatch.setattr(platform, "_dtensor_random", lambda device: None)
    with stage_rng_context(SimpleNamespace(type=kind, index=2)):
        assert calls == [{"devices": devices, "device_type": backend}]
    assert calls == [{"devices": devices, "device_type": backend}]

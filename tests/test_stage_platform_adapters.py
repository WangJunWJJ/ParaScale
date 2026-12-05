# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午9:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Stage adapter isolation and early qualification contracts."""

import builtins
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("kind", ["cpu", "cuda", "npu"])
def test_metric_dtype_and_sync_preserve_device_behavior(monkeypatch, kind):
    from parascale.parallel import platform

    sync = Mock()
    fake = SimpleNamespace(float32=object(), float64=object())
    setattr(fake, kind, SimpleNamespace(synchronize=sync))
    monkeypatch.setitem(sys.modules, "torch", fake)
    device = SimpleNamespace(type=kind, index=2)
    expected = fake.float32 if kind == "npu" else fake.float64
    assert platform.collective_metric_dtype(device) is expected
    platform.synchronize(device)
    if kind == "cpu":
        sync.assert_not_called()
    else:
        sync.assert_called_once_with(device)


def test_cuda_selection_never_imports_npu_plugin(monkeypatch):
    from parascale.parallel import platform

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "torch_npu":
            raise AssertionError("CUDA must not load the NPU plugin")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    adapter = platform.stage_platform("cuda")
    assert adapter.backend == "nccl"
    adapter.validate(SimpleNamespace(__version__="2.9.1+cu128"), None, "fp32")
    assert adapter.runtime_identity() == {}


@pytest.mark.parametrize(
    "kind,version,plugin",
    [
        ("cuda", "2.7.1", None),
        ("npu", "2.9.1", "2.7.1.post4"),
        ("npu", "2.7.1", "2.7.1.post3"),
    ],
)
def test_unqualified_runtime_rejected_before_device_or_group(
    monkeypatch, kind, version, plugin
):
    pytest.importorskip("torch")
    from parascale.runtime import stage_train_runner as runner
    from tests.test_stage_runner import launch_env

    launch_env(monkeypatch)
    api = SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 2, set_device=Mock()
    )
    fake = SimpleNamespace(
        __version__=version, device=Mock(return_value=SimpleNamespace(type=kind))
    )
    setattr(fake, kind, api)
    monkeypatch.setattr(runner, "torch", fake)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__version__=plugin))
    init = Mock()
    monkeypatch.setattr(
        runner,
        "dist",
        SimpleNamespace(is_initialized=lambda: False, init_process_group=init),
    )
    plan = SimpleNamespace(
        accelerator=kind,
        timeout_seconds=180,
        config=SimpleNamespace(precision="fp32"),
        topology=SimpleNamespace(world_size=2, dp_size=2, tp_size=1, pp_size=1),
    )
    with pytest.raises(RuntimeError, match="torch"):
        runner._initialize(plan)
    api.set_device.assert_not_called()
    init.assert_not_called()
    fake.device.assert_not_called()


def test_implementation_hashes_include_stage_rng_and_adapters():
    from parascale.runtime.stage_identity import _implementation_hashes

    hashes = _implementation_hashes()
    assert "runtime/training/stage_rng.py" in hashes
    for kind in ("cuda", "npu", "cpu"):
        assert f"parallel/platform_adapters/{kind}.py" in hashes

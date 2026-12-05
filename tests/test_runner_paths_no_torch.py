# -*- coding: utf-8 -*-
# @Time : 2026/11/26 下午5:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Pytest parses PYTEST_ADDOPTS using POSIX shlex on every platform."""

import shlex
from pathlib import PurePosixPath, PureWindowsPath

import pytest

from tests import distributed_runtime_smoke, run_tests


@pytest.mark.parametrize("root", [PureWindowsPath("E:/ParaScale data/tests"), PurePosixPath("/tmp/ParaScale data/tests")])
def test_pytest_options_preserve_absolute_path(root):
    assert shlex.split(run_tests.pytest_options(root)) == [
        f"--basetemp={(root / 'pytest').as_posix()}", "-p", "no:cacheprovider"
    ]


def test_native_smoke_argument_is_accepted_without_torch(monkeypatch):
    monkeypatch.setattr("sys.argv", ["distributed_runtime_smoke.py", "--backend", "native"])
    monkeypatch.setattr(distributed_runtime_smoke.importlib.util, "find_spec", lambda name: None)
    assert distributed_runtime_smoke.main() == 0


def test_distributed_all_includes_native_ddp_probe(monkeypatch):
    commands = []
    monkeypatch.setattr(run_tests.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(run_tests, "run", lambda cmd, env=None: commands.append(cmd))
    run_tests.run_distributed_smoke("all", {})
    assert [cmd[-1] for cmd in commands] == ["native", "fsdp", "deepspeed"]


def test_native_smoke_selects_distributed_backend(monkeypatch):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from parascale.runtime import backends

    class BackendSelected(Exception):
        pass

    def inspect_backend(**kwargs):
        assert kwargs["config"].training_backend == "native_ddp"
        raise BackendSelected

    model = SimpleNamespace(parameters=lambda: [])
    model.to = lambda rank: model
    monkeypatch.setattr("sys.argv", ["distributed_runtime_smoke.py", "--backend", "native"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda rank: None)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    monkeypatch.setattr(torch.nn, "Linear", lambda *args: model)
    monkeypatch.setattr(torch.optim, "AdamW", lambda *args, **kwargs: object())
    monkeypatch.setattr(backends, "create_runtime_training_backend", inspect_backend)
    with pytest.raises(BackendSelected):
        distributed_runtime_smoke.main()

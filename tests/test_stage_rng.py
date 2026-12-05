# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Stage random-state protection must stay within the rank's device."""

import random
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("fail", [False, True])
def test_stage_rng_restores_host_cpu_without_enumerating_devices(monkeypatch, fail):
    from parascale.runtime.training.stage_rng import preserve_stage_rng

    def forbidden(*args, **kwargs):
        raise AssertionError("unrelated accelerator must not be accessed")

    monkeypatch.setattr(torch.cuda, "get_rng_state_all", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_available=forbidden), raising=False
    )
    host, cpu = random.getstate(), torch.get_rng_state().clone()
    try:
        with preserve_stage_rng(torch.device("cpu")):
            random.random()
            torch.rand(3)
            if fail:
                raise RuntimeError("expected")
    except RuntimeError:
        assert fail
    assert random.getstate() == host
    assert torch.equal(torch.get_rng_state(), cpu)


def test_stage_rng_delegates_exact_device_and_restores_numpy(monkeypatch):
    import numpy as np

    from parascale.runtime.training import stage_rng

    calls = []
    device = SimpleNamespace(type="npu", index=3)

    @contextmanager
    def guard(selected):
        assert selected is device
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("exit")

    monkeypatch.setattr(stage_rng, "stage_rng_context", guard)
    before = np.random.get_state()
    with stage_rng.preserve_stage_rng(device):
        np.random.rand(5)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert calls == ["enter", "exit"]


def test_data_resume_uses_injected_rng_scope(monkeypatch):
    from parascale.runtime.training.data_state import DataResumeController

    calls = []

    @contextmanager
    def guard():
        calls.append("enter")
        yield
        calls.append("exit")

    controller = DataResumeController(
        SimpleNamespace(state=SimpleNamespace(data_state={"present": True})),
        rng_context=guard,
    )
    monkeypatch.setattr(controller, "_prepare_iterator", lambda data: iter(data))
    assert list(controller.prepare_iterator([1, 2])) == [1, 2]
    assert calls == ["enter", "exit"]

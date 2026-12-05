# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午1:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Pinned DTensor RNG lifecycle without accelerator allocation or collectives."""

from contextlib import contextmanager, nullcontext
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

import torch.distributed.tensor._random as native  # noqa: E402

from parascale.parallel import distributed_checkpoint as checkpoint  # noqa: E402
from parascale.parallel import platform  # noqa: E402
from tests.test_distributed_checkpoint import runtime as runtime  # noqa: E402


@pytest.fixture(params=["2.7.1", "2.9.1"])
def tracker_env(monkeypatch, request):
    version = request.param
    device = torch.device("cuda:0")
    tracker = object.__new__(native.OffsetBasedRNGTracker)
    tracker._device = device
    tracker._use_distribute_region = True
    if version == "2.7.1":
        tracker._states = {"parallel-rng": torch.arange(16, dtype=torch.uint8)}
        if not hasattr(type(tracker), "rng_states"):
            monkeypatch.setattr(
                type(tracker),
                "rng_states",
                property(lambda self: self._states),
                raising=False,
            )
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(native, "_rng_tracker", tracker)
    generator = Mock()
    monkeypatch.setattr(torch, "Generator", Mock(return_value=generator))
    fork = torch.random.fork_rng

    @contextmanager
    def cpu_fork(**kwargs):
        with fork(devices=[]):
            yield

    monkeypatch.setattr(torch.random, "fork_rng", cpu_fork)
    return version, device, tracker, generator


@pytest.mark.parametrize("failure", [False, True])
def test_eval_restores_tracker_identity_state_and_flag(tracker_env, failure):
    version, device, tracker, _ = tracker_env
    before = platform.capture_dtensor_rng(device)
    with pytest.raises(RuntimeError) if failure else nullcontext():
        with platform.stage_rng_context(device):
            tracker.distribute_region_enabled = False
            if version == "2.7.1":
                tracker.rng_states["parallel-rng"].zero_()
            native._rng_tracker = None
            if failure:
                raise RuntimeError("injected")
    assert native._rng_tracker is tracker
    after = platform.capture_dtensor_rng(device)
    assert after.keys() == before.keys()
    assert after["enabled"] is True
    if version == "2.7.1":
        torch.testing.assert_close(after["state"], before["state"])


def test_eval_removes_lazily_created_tracker(tracker_env):
    _, device, tracker, _ = tracker_env
    native._rng_tracker = None
    with platform.stage_rng_context(device):
        native._rng_tracker = tracker
    assert native._rng_tracker is None


def test_validate_is_nonmutating_and_restore_reuses_live_tracker(tracker_env):
    version, device, tracker, generator = tracker_env
    saved = platform.capture_dtensor_rng(device)
    tracker.distribute_region_enabled = False
    if version == "2.7.1":
        tracker.rng_states["parallel-rng"].zero_()
    platform.validate_dtensor_rng(saved, device)
    assert native._rng_tracker is tracker
    assert tracker.distribute_region_enabled is False
    if version == "2.7.1":
        assert not tracker.rng_states["parallel-rng"].any()
        generator.set_state.assert_called()
    platform.restore_dtensor_rng(saved, device, mesh=None)
    assert native._rng_tracker is tracker
    assert tracker.distribute_region_enabled is True
    if version == "2.7.1":
        torch.testing.assert_close(tracker.rng_states["parallel-rng"], saved["state"])
        assert (
            tracker.rng_states["parallel-rng"].data_ptr() != saved["state"].data_ptr()
        )


def test_fresh_load_constructs_only_during_apply_without_sync(tracker_env, monkeypatch):
    _, device, tracker, _ = tracker_env
    saved = platform.capture_dtensor_rng(device)
    native._rng_tracker = None
    mesh = object()
    constructor = Mock(return_value=tracker)
    # Patch __init__, retaining the native class used by validation.
    monkeypatch.setattr(
        native.OffsetBasedRNGTracker,
        "__init__",
        lambda self, *a, **k: constructor(*a, **k),
    )
    platform.validate_dtensor_rng(saved, device)
    constructor.assert_not_called()

    # Provide the attributes normally established by the native constructor.
    def initialize(self, passed_mesh, *, run_state_sync):
        constructor(passed_mesh, run_state_sync=run_state_sync)
        self.__dict__.update(tracker.__dict__)

    monkeypatch.setattr(native.OffsetBasedRNGTracker, "__init__", initialize)
    platform.restore_dtensor_rng(saved, device, mesh=mesh)
    constructor.assert_called_once_with(mesh, run_state_sync=False)
    assert native._rng_tracker is not tracker


@pytest.mark.parametrize("bad", ["version", "device", "enabled", "extra", "state"])
def test_bad_snapshot_rejected_without_live_mutation(tracker_env, bad):
    version, device, tracker, _ = tracker_env
    saved = platform.capture_dtensor_rng(device)
    if bad == "version":
        saved["torch_version"] = "2.15.0"
    elif bad == "device":
        saved["device"] = "cuda:1"
    elif bad == "enabled":
        saved["enabled"] = 1
    elif bad == "extra":
        saved["unexpected"] = 1
    else:
        saved["state"] = torch.zeros(4)
    with pytest.raises((ValueError, RuntimeError)):
        platform.validate_dtensor_rng(saved, device)
    assert native._rng_tracker is tracker
    assert tracker.distribute_region_enabled is True


def test_absent_snapshot_clears_stale_tracker_only_during_apply(tracker_env):
    _, device, tracker, _ = tracker_env
    platform.validate_dtensor_rng(None, device)
    assert native._rng_tracker is tracker
    platform.restore_dtensor_rng(None, device, mesh=None)
    assert native._rng_tracker is None


@pytest.fixture
def checkpoint_tracker(tracker_env, monkeypatch):
    _, device, _, _ = tracker_env
    # Exercise checkpoint transaction boundaries on CPU while the helper tests
    # above independently cover accelerator-specific state validation.
    monkeypatch.setattr(
        checkpoint,
        "capture_dtensor_rng",
        lambda _: platform.capture_dtensor_rng(device),
        raising=False,
    )
    monkeypatch.setattr(
        checkpoint,
        "validate_dtensor_rng",
        lambda saved, _: platform.validate_dtensor_rng(saved, device),
        raising=False,
    )
    apply = Mock(
        side_effect=lambda saved, _, **kwargs: platform.restore_dtensor_rng(
            saved, device, **kwargs
        )
    )
    monkeypatch.setattr(checkpoint, "restore_dtensor_rng", apply, raising=False)
    return apply


def test_checkpoint_roundtrip_includes_optional_tracker(
    tracker_env, checkpoint_tracker, runtime, tmp_path
):
    _, device, tracker, _ = tracker_env
    trainer, optimizer, _ = runtime
    trainer.mesh = object()
    checkpoint.save_checkpoint(trainer, tmp_path, optimizer, step=3)
    payload = torch.load(tmp_path / "rank-00000.pt", weights_only=False)
    assert payload["dtensor_rng"]["enabled"] is True
    tracker.distribute_region_enabled = False
    checkpoint.load_checkpoint(trainer, tmp_path, optimizer)
    assert tracker.distribute_region_enabled is True
    checkpoint_tracker.assert_called_once()


def test_absent_tracker_preserves_legacy_payload(
    tracker_env, checkpoint_tracker, runtime, tmp_path
):
    _, _, tracker, _ = tracker_env
    native._rng_tracker = None
    trainer, optimizer, _ = runtime
    checkpoint.save_checkpoint(trainer, tmp_path, optimizer, step=3)
    payload = torch.load(tmp_path / "rank-00000.pt", weights_only=False)
    assert "dtensor_rng" not in payload
    native._rng_tracker = tracker
    checkpoint.load_checkpoint(trainer, tmp_path, optimizer)
    assert native._rng_tracker is None


def test_peer_validation_failure_does_not_apply_tracker(
    tracker_env, checkpoint_tracker, runtime, tmp_path, monkeypatch
):
    _, _, tracker, _ = tracker_env
    trainer, optimizer, _ = runtime
    trainer.mesh = object()
    checkpoint.save_checkpoint(trainer, tmp_path, optimizer, step=3)
    tracker.distribute_region_enabled = False
    phases = []

    def gather(output, value):
        if value is None:
            phases.append(value)
        # Inject a peer rejection at payload validation, after local validation.
        output[:] = [
            "peer rejected RNG" if value is None and len(phases) == 2 else value
        ]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="peer rejected RNG"):
        checkpoint.load_checkpoint(trainer, tmp_path, optimizer)
    checkpoint_tracker.assert_not_called()
    assert native._rng_tracker is tracker
    assert not tracker.distribute_region_enabled

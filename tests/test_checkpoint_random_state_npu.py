# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Real single-NPU RNG checks; isolate one physical card before pytest starts."""

import copy
import importlib
import importlib.util
import random
from types import SimpleNamespace

import pytest


@pytest.fixture
def npu_torch():
    for name in ("torch", "torch_npu"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"real NPU RNG test requires {name}")
    torch = importlib.import_module("torch")
    # Installed-but-broken accelerator runtimes must fail rather than silently skip.
    importlib.import_module("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no available NPU for real RNG validation")
    if torch.npu.device_count() != 1:
        pytest.fail("isolate exactly one NPU with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    torch.empty(1, device="npu:0")
    torch.npu.synchronize()

    from parascale.runtime.training.random_state import (
        capture_rng_state,
        restore_rng_state,
    )

    original = capture_rng_state(torch)
    assert len(original["torch_npu"]) == 1
    try:
        random.seed(51)
        torch.manual_seed(51)
        torch.npu.manual_seed(51)
        yield torch
    finally:
        torch.npu.synchronize()
        restore_rng_state(original, torch)


def _draw(torch):
    return {
        "python": random.random(),
        "cpu": torch.rand(64, device="cpu"),
        "npu": torch.rand(64, device="npu:0").cpu(),
    }


def _assert_equal(torch, left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_equal(torch, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right)
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_equal(torch, first, second)
    else:
        assert left == right


def _checkpoint(tmp_path):
    from parascale.checkpoint import CheckpointManager
    from parascale.runtime.training.checkpointing import CheckpointController

    # A minimal engine shell exercises real controller I/O, not model training.
    loads = []
    engine = SimpleNamespace(
        config=SimpleNamespace(training_backend="native"),
        state=SimpleNamespace(global_step=3, last_metrics={}, consumed_samples=6),
        training_backend=SimpleNamespace(
            name="native", state_dict=lambda: {}, load_state_dict=loads.append,
        ),
        plan=lambda: SimpleNamespace(to_dict=lambda: {}),
    )
    return engine, CheckpointController(engine), CheckpointManager(str(tmp_path)), loads


def test_real_npu_and_cpu_rng_restore(npu_torch):
    from parascale.runtime.training.random_state import (
        capture_rng_state,
        restore_rng_state,
        validate_rng_state,
    )

    torch = npu_torch
    saved = capture_rng_state(torch)
    expected = _draw(torch)
    next_draw = _draw(torch)
    assert not torch.equal(expected["cpu"], next_draw["cpu"])
    assert not torch.equal(expected["npu"], next_draw["npu"])
    advanced = capture_rng_state(torch)
    validate_rng_state(saved, torch)
    _assert_equal(torch, capture_rng_state(torch), advanced)
    restore_rng_state(saved, torch)
    _assert_equal(torch, _draw(torch), expected)


def test_real_npu_rng_weights_only_disk_roundtrip(npu_torch, tmp_path):
    from parascale.runtime.training.random_state import (
        capture_rng_state,
        restore_rng_state,
        validate_rng_state,
    )

    torch = npu_torch
    saved = capture_rng_state(torch)
    path = tmp_path / "npu_rng.pt"
    torch.save(saved, path)
    expected = _draw(torch)
    _draw(torch)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    assert path.stat().st_size > 0
    _assert_equal(torch, restored, saved)
    validate_rng_state(restored, torch)
    restore_rng_state(restored, torch)
    _assert_equal(torch, _draw(torch), expected)


def test_real_npu_checkpoint_controller_restores_rng(npu_torch, tmp_path):
    torch = npu_torch
    engine, controller, manager, loads = _checkpoint(tmp_path)
    controller.save(manager)
    assert manager.validate(3).ok
    payload = torch.load(
        manager.payload_path(3, "rank-00000/runtime_state.pt"),
        map_location="cpu", weights_only=True,
    )
    assert len(payload["rng_state"]["torch_npu"]) == 1
    expected = _draw(torch)
    _draw(torch)
    engine.state.global_step = 99
    manifest = controller.load(manager, 3)
    assert manifest.metadata["runtime_state_loaded"] is True
    assert manifest.metadata["backend_state_loaded"] is True
    assert engine.state.global_step == 3
    assert loads == [{}]
    _assert_equal(torch, _draw(torch), expected)


@pytest.mark.parametrize("fault", ["null", "count", "dtype", "shape", "size"])
def test_real_npu_corrupt_rng_rejected_before_restore(npu_torch, tmp_path, fault):
    from parascale.runtime.training.random_state import capture_rng_state

    torch = npu_torch
    engine, controller, manager, loads = _checkpoint(tmp_path)
    controller.save(manager)
    manifest = manager.read_manifest(3)
    entry = next(item for item in manifest.files if item["role"] == "runtime_state")
    path = manager.resolve_payload_path(manifest, entry)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    original = payload["rng_state"]["torch_npu"][0]
    corruptions = {
        "null": None,
        "count": [],
        "dtype": [original.float()],
        "shape": [original.unsqueeze(0)],
        "size": [original[:-1]],
    }
    payload["rng_state"]["torch_npu"] = corruptions[fault]
    torch.save(payload, path)
    # Rehash the deliberate corruption so the RNG preflight, not the digest, fails.
    entry.pop("sha256")
    entry.pop("size_bytes")
    manager.write_manifest(manifest)
    assert manager.validate(3).ok
    engine.state.global_step = 99
    _draw(torch)
    before_rng = capture_rng_state(torch)
    before_engine = copy.deepcopy(vars(engine.state))
    with pytest.raises(ValueError, match="Invalid checkpoint RNG state.*npu"):
        controller.load(manager, 3)
    assert loads == []
    assert vars(engine.state) == before_engine
    _assert_equal(torch, capture_rng_state(torch), before_rng)

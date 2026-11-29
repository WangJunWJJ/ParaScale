# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午1:20
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Resume preflight must reject invalid state without changing live training."""

import copy
import random
import shutil
import sys
from types import SimpleNamespace

import pytest

from parascale.checkpoint import CheckpointManager
from parascale.runtime.training.checkpointing import CheckpointController
from parascale.runtime.training.data_state import DataResumeController
from parascale.runtime.training.random_state import capture_rng_state


def _runtime(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    calls = []

    def restore(state):
        calls.append("backend")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])

    backend = SimpleNamespace(
        name="native", optimizer=optimizer, load_state_dict=restore,
        state_dict=lambda: {"model": model.state_dict(), "optimizer": optimizer.state_dict()},
    )
    engine = SimpleNamespace(
        config=SimpleNamespace(training_backend="native"), training_backend=backend,
        state=SimpleNamespace(global_step=4, last_metrics={}, consumed_samples=8,
                              consumed_micro_batches=4, data_state={}),
        plan=lambda: SimpleNamespace(to_dict=lambda: {}),
        _local_rank=lambda: 0,
    )
    engine.data_resume = DataResumeController(engine)
    controller = CheckpointController(engine)
    manager = CheckpointManager(str(tmp_path))
    controller.save(manager)
    with torch.no_grad():
        model.weight.add_(10)
    optimizer.param_groups[0]["lr"] = 0.7
    engine.state.global_step = 99
    return torch, model, optimizer, engine, controller, manager, calls


def _assert_equal(left, right, torch):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_equal(left[key], right[key], torch)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_equal(a, b, torch)
    else:
        assert left == right


@pytest.mark.parametrize("fault", [
    "null_cpu", "short_cpu", "wrong_cpu_dtype", "missing_python", "bad_python",
    "null_numpy", "bad_numpy", "cuda_unavailable", "npu_unavailable",
    "null_cuda", "unknown_accelerator",
])
@pytest.mark.parametrize("setup", [False, True])
def test_malformed_rng_rejected_before_any_mutation(tmp_path, monkeypatch, fault, setup):
    torch, model, optimizer, engine, controller, manager, calls = _runtime(tmp_path)
    manifest = manager.read_manifest(4)
    entry = next(item for item in manifest.files if item["role"] == "runtime_state")
    path = manager.resolve_payload_path(manifest, entry)
    payload = torch.load(path, weights_only=True)
    rng = payload["rng_state"]
    if fault == "null_cpu":
        rng["torch_cpu"] = None
    elif fault == "short_cpu":
        rng["torch_cpu"] = torch.zeros(1, dtype=torch.uint8)
    elif fault == "wrong_cpu_dtype":
        rng["torch_cpu"] = rng["torch_cpu"].float()
    elif fault == "missing_python":
        rng.pop("python")
    elif fault == "bad_python":
        rng["python"] = (999, (), None)
    elif fault == "null_numpy":
        rng["numpy"] = None
    elif fault == "bad_numpy":
        rng["numpy"] = ("invalid", [], 0, 0, 0.0)
    elif fault in {"cuda_unavailable", "npu_unavailable"}:
        name = fault.split("_")[0]
        monkeypatch.setattr(torch, name, SimpleNamespace(is_available=lambda: False), raising=False)
        rng["torch_" + name] = [torch.zeros(8, dtype=torch.uint8)]
    elif fault == "null_cuda":
        rng["torch_cuda"] = None
    else:
        rng["torch_xpu"] = [torch.zeros(8, dtype=torch.uint8)]
    torch.save(payload, path)
    entry.pop("sha256")
    entry.pop("size_bytes")
    manager.write_manifest(manifest)
    assert manager.validate(4).ok
    before = copy.deepcopy((model.state_dict(), optimizer.state_dict(), vars(engine.state),
                            capture_rng_state(torch)))
    setup_calls = []
    def forbidden_setup(**kwargs):
        setup_calls.append(kwargs)
        pytest.fail("backend setup before RNG preflight")

    monkeypatch.setattr("parascale.runtime.backends.create_runtime_training_backend",
                        forbidden_setup)
    with pytest.raises((ValueError, RuntimeError), match="RNG"):
        controller.load(manager, 4, **({"model": model, "optimizer": optimizer} if setup else {}))
    assert not calls and not setup_calls
    _assert_equal(before, (model.state_dict(), optimizer.state_dict(), vars(engine.state),
                           capture_rng_state(torch)), torch)


def test_copied_manifest_rejected_before_payload_access(tmp_path, monkeypatch):
    torch, model, optimizer, engine, controller, manager, calls = _runtime(tmp_path)
    wrong = manager.manifest_path(3)
    wrong.parent.mkdir()
    shutil.copyfile(manager.manifest_path(4), wrong)
    before = copy.deepcopy((model.state_dict(), optimizer.state_dict(), vars(engine.state),
                            capture_rng_state(torch)))
    monkeypatch.setattr(manager, "validate_manifest", lambda _: pytest.fail("payload access"))
    with pytest.raises(ValueError, match="step"):
        controller.load(manager, 3)
    assert not calls
    _assert_equal(before, (model.state_dict(), optimizer.state_dict(), vars(engine.state),
                           capture_rng_state(torch)), torch)


def test_valid_rng_preflight_is_private_and_numpy_is_optional(monkeypatch):
    torch = pytest.importorskip("torch")
    from parascale.runtime.training.random_state import validate_rng_state

    saved = capture_rng_state(torch)
    random.random()
    torch.rand(1)
    before = capture_rng_state(torch)
    validate_rng_state(saved, torch)
    _assert_equal(before, capture_rng_state(torch), torch)
    monkeypatch.setitem(sys.modules, "numpy", None)
    without_numpy = capture_rng_state(torch)
    validate_rng_state(without_numpy, torch)
    if "numpy" in saved:
        with pytest.raises(ValueError, match="RNG"):
            validate_rng_state(saved, torch)


@pytest.mark.parametrize("fault", ["count", "dtype", "shape", "size", "null"])
def test_npu_sidecar_structure_checked_without_restoring(monkeypatch, fault):
    torch = pytest.importorskip("torch")
    from parascale.runtime.training.random_state import validate_rng_state

    rng = capture_rng_state(torch)
    expected = torch.zeros(8, dtype=torch.uint8)
    calls = []
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        is_available=lambda: True, get_rng_state_all=lambda: [expected],
        set_rng_state_all=lambda state: calls.append(state),
    ), raising=False)
    values = {"count": [], "dtype": [expected.float()], "shape": [expected.reshape(2, 4)],
              "size": [expected[:1]], "null": None}
    rng["torch_npu"] = values[fault]
    with pytest.raises(ValueError, match="RNG"):
        validate_rng_state(rng, torch)
    assert not calls
    rng["torch_npu"] = [expected.clone()]
    validate_rng_state(rng, torch)
    assert not calls

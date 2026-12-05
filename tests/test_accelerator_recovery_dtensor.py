# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午1:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""CPU-only controls for the opt-in DTensor recovery probe."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
validator = importlib.import_module(
    "tests.benchmarks.scripts.validate_accelerator_recovery"
)


@pytest.mark.parametrize("accelerator", ["cuda", "npu"])
@pytest.mark.parametrize("layout", [(1, 2, 1), (2, 2, 2)])
def test_dtensor_probe_cli(accelerator, layout):
    argv = [accelerator, *map(str, layout), "reference", "unused"]
    assert not validator.parse_args(argv).dtensor_rng
    assert validator.parse_args(argv + ["--dtensor-rng"]).dtensor_rng


def test_dtensor_probe_requires_tp2():
    with pytest.raises(SystemExit):
        validator.parse_args(
            ["npu", "2", "1", "2", "reference", "unused", "--dtensor-rng"]
        )


@pytest.mark.parametrize("separate", [True, False])
def test_native_tracker_snapshot_is_detached_and_exact(monkeypatch, separate):
    from torch.distributed.tensor import _random

    state = torch.tensor([123, 456], dtype=torch.int64).view(torch.uint8)
    tracker = SimpleNamespace(distribute_region_enabled=True)
    if separate:
        tracker.rng_states = {"parallel-rng": state}
    else:
        tracker._get_device_state = lambda: state
    monkeypatch.setattr(_random, "_rng_tracker", tracker)
    before = validator.dtensor_tracker_snapshot()
    summary = validator.dtensor_tracker_summary(before)
    assert summary["states"]["parallel-rng"] == state.tolist()
    state[-1] += 1
    with pytest.raises(AssertionError, match="mismatch"):
        validator.compare_tree(validator.dtensor_tracker_snapshot(), before)
    assert summary["states"]["parallel-rng"] != state.tolist()


def test_tracker_snapshot_refuses_uninitialized_tracker(monkeypatch):
    from torch.distributed.tensor import _random

    monkeypatch.setattr(_random, "_rng_tracker", None)
    with pytest.raises(AssertionError, match="initialized"):
        validator.dtensor_tracker_snapshot()


def test_real_dtensor_api_is_requested_and_affects_only_training(monkeypatch):
    from torch.distributed import tensor

    mesh = object()
    draw = Mock(return_value=SimpleNamespace(to_local=lambda: torch.full((16,), 0.5)))
    monkeypatch.setattr(tensor, "rand", draw)
    loss_fn = validator.ProbeLoss()
    loss_fn.dtensor_mesh = mesh
    inputs = torch.ones(2, 3, requires_grad=True)
    targets = torch.zeros_like(inputs)
    loss = loss_fn(inputs, targets)
    torch.testing.assert_close(loss, torch.tensor(1.005))
    loss.backward()
    torch.testing.assert_close(inputs.grad, torch.full_like(inputs, 2 * 1.005 / 6))
    with torch.no_grad():
        torch.testing.assert_close(loss_fn(inputs, targets), torch.tensor(1.0))
    assert draw.call_count == 2
    assert draw.call_args.kwargs["device_mesh"] is mesh
    assert isinstance(draw.call_args.kwargs["placements"][0], tensor.Replicate)


def test_default_loss_never_calls_dtensor_random(monkeypatch):
    from torch.distributed import tensor

    monkeypatch.setattr(tensor, "rand", Mock(side_effect=AssertionError("opt-in only")))
    result = validator.ProbeLoss()(torch.ones(2), torch.zeros(2))
    assert result.item() == 1.0


def test_eval_summary_tracker_does_not_enter_numerical_gate_loop(monkeypatch):
    state = {
        "dtensor_rng": {"states": {"parallel-rng": torch.zeros(16, dtype=torch.uint8)}}
    }
    monkeypatch.setattr(validator, "snapshot", lambda *args: state)
    monkeypatch.setattr(validator, "assert_binding", lambda *args: None)
    inputs = torch.ones(2, 3)
    trainer = SimpleNamespace(
        module=None,
        pp_rank=0,
        dp_rank=0,
        config=SimpleNamespace(pp_size=1, world_size=2),
        evaluate=lambda *args, **kwargs: SimpleNamespace(loss=1.0, output=inputs),
    )
    checks = validator.check_eval(
        trainer,
        None,
        None,
        SimpleNamespace(dtensor_mesh=object()),
        inputs,
        torch.zeros_like(inputs),
        [],
        reference=torch.nn.Identity(),
        full_inputs=inputs,
        full_targets=torch.zeros_like(inputs),
    )
    assert checks["loss"]["passed"] and checks["output"]["passed"]
    assert checks["dtensor_rng"]["states"]["parallel-rng"] == [0] * 16

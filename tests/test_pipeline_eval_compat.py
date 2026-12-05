# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Native single-stage coverage for the pinned pipeline evaluation adapter."""

import copy

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    torch.__version__.split("+")[0] not in ("2.7.1", "2.9.1"),
    reason="Native pipeline internals are qualified only on Torch 2.7.1/2.9.1",
)

from parascale.parallel.pipeline_stage import (  # noqa: E402
    PrecisionPipelineStage,
    pipeline_schedule_type,
)


@pytest.fixture
def stage_factory(monkeypatch):
    # No communication occurs for one stage; keep this test process-group free.
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")

    def create(module):
        return PrecisionPipelineStage(
            module,
            0,
            1,
            torch.device("cpu"),
            torch.ones(2, 3),
            group=None,
            precision="fp32",
        )

    return create


@pytest.mark.parametrize("name", ["gpipe", "1f1b"])
@pytest.mark.parametrize("trained", [False, True])
@pytest.mark.parametrize("outputs", [False, True])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_native_eval_preserves_next_training_update(
    stage_factory, name, trained, outputs, reduction
):
    module = torch.nn.Linear(3, 2)
    reference = copy.deepcopy(module)
    stage = stage_factory(module)
    baseline_stage = stage_factory(reference)
    loss_fn = torch.nn.MSELoss(reduction=reduction)
    # Same already-normalized microbatch loss supplied by the shared executor.
    scale = 1 / 8 if reduction == "sum" else 1 / 2

    def loss(output, target):
        return loss_fn(output, target) * scale

    schedule = pipeline_schedule_type(name)(stage, 2, loss_fn=loss, scale_grads=False)
    baseline = pipeline_schedule_type(name)(
        baseline_stage, 2, loss_fn=loss, scale_grads=False
    )
    inputs, targets = torch.randn(4, 3), torch.randn(4, 2)
    if trained:
        schedule.step(inputs, target=targets)
        baseline.step(inputs, target=targets)
    gradients = [
        (p.grad, None if p.grad is None else p.grad.clone())
        for p in module.parameters()
    ]
    original_backward = stage.has_backward
    original_initialized = schedule._stage_initialized
    infra = {
        key: getattr(stage, key)
        for key in (
            "args_recv_info",
            "act_send_info",
            "grad_recv_info",
            "grad_send_info",
            "chunks",
        )
    }
    losses = []
    result = schedule.eval(
        inputs, target=targets, losses=losses, return_outputs=outputs
    )
    with torch.no_grad():
        expected = reference(inputs)
        expected_losses = [
            loss(x, y) for x, y in zip(expected.chunk(2), targets.chunk(2))
        ]
    torch.testing.assert_close(torch.stack(losses), torch.stack(expected_losses))
    assert (result is not None) == outputs
    if outputs:
        torch.testing.assert_close(result, expected)
        assert not result.requires_grad
    assert stage.has_backward == original_backward
    assert not stage.retain_outputs
    assert not stage.fwd_cache and not stage.output_chunks
    assert not schedule._internal_losses
    if not hasattr(torch.distributed.pipelining.ScheduleGPipe, "eval"):
        assert schedule._stage_initialized == original_initialized
        for key, value in infra.items():
            assert getattr(stage, key) is value
    for parameter, (original, value) in zip(module.parameters(), gradients):
        assert parameter.grad is original
        if value is not None:
            torch.testing.assert_close(parameter.grad, value)
    schedule.step(inputs, target=targets)
    baseline.step(inputs, target=targets)
    for left, right in zip(module.parameters(), reference.parameters()):
        torch.testing.assert_close(left.grad, right.grad)


@pytest.mark.parametrize("name", ["gpipe", "1f1b"])
@pytest.mark.parametrize("trained", [False, True])
@pytest.mark.parametrize("failure", ["forward", "loss", "initialize", "merge"])
def test_legacy_eval_restores_all_stage_state_on_failure(
    stage_factory, monkeypatch, name, trained, failure
):
    if hasattr(torch.distributed.pipelining.ScheduleGPipe, "eval"):
        pytest.skip("2.7.1 fallback lifecycle")
    module = torch.nn.Linear(3, 2)
    stage = stage_factory(module)
    schedule = pipeline_schedule_type(name)(
        stage, 2, loss_fn=torch.nn.MSELoss(), scale_grads=False
    )
    inputs, targets = torch.randn(4, 3), torch.randn(4, 2)
    if trained:
        schedule.step(inputs, target=targets)
    stage.retain_outputs = True
    # Retain sentinel cache entries too, not just empty containers.
    stage.fwd_cache[99] = object()
    stage.output_chunks.append(object())
    schedule._internal_losses.append(object())
    state = dict(vars(stage))
    containers = {
        key: copy.copy(value)
        for key, value in state.items()
        if isinstance(value, (dict, list))
    }
    initialized = schedule._stage_initialized
    internal_losses = list(schedule._internal_losses)

    def fail(*args, **kwargs):
        raise RuntimeError("injected evaluation failure")

    with monkeypatch.context() as patch:
        if failure == "forward":
            patch.setattr(module, "forward", fail)
        elif failure == "loss":
            patch.setattr(schedule, "_loss_fn", fail)
        elif failure == "initialize":
            patch.setattr(stage, "_prepare_forward_infra", fail)
        else:
            patch.setattr(
                torch.distributed.pipelining.ScheduleGPipe, "_merge_outputs", fail
            )
        with pytest.raises(RuntimeError):
            schedule.eval(inputs, target=targets, losses=[], return_outputs=True)
    assert vars(stage).keys() == state.keys()
    for key, value in state.items():
        assert getattr(stage, key) is value, key
    for key, value in containers.items():
        assert getattr(stage, key) == value, key
    assert schedule._stage_initialized == initialized
    assert schedule._internal_losses == internal_losses


def test_eval_rejects_gradient_scaling(stage_factory):
    stage = stage_factory(torch.nn.Linear(3, 2))
    schedule = pipeline_schedule_type("gpipe")(stage, 2, loss_fn=torch.nn.MSELoss())
    with pytest.raises(ValueError, match="scale_grads=False"):
        schedule.eval(torch.ones(4, 3), target=torch.ones(4, 2))


@pytest.mark.parametrize("name", ["gpipe", "1f1b"])
def test_native_eval_is_preferred_when_available(stage_factory, monkeypatch, name):
    stage = stage_factory(torch.nn.Linear(3, 2))
    schedule_type = pipeline_schedule_type(name)
    schedule = schedule_type(stage, 2, loss_fn=torch.nn.MSELoss(), scale_grads=False)
    seen = []

    def native_eval(self, *args, **kwargs):
        seen.append((self, args, kwargs))
        return "native result"

    monkeypatch.setattr(schedule_type.__bases__[1], "eval", native_eval, raising=False)
    inputs, targets, losses = torch.ones(4, 3), torch.ones(4, 2), []
    assert (
        schedule.eval(inputs, target=targets, losses=losses, return_outputs=True)
        == "native result"
    )
    assert seen[0][0] is schedule
    assert seen[0][1][0] is inputs
    assert seen[0][2] == dict(target=targets, losses=losses, return_outputs=True)


def test_legacy_eval_does_not_mutate_training_receive_buffers(
    stage_factory, monkeypatch
):
    if hasattr(torch.distributed.pipelining.ScheduleGPipe, "eval"):
        pytest.skip("2.7.1 fallback lifecycle")
    module = torch.nn.Linear(3, 2)
    stage = PrecisionPipelineStage(
        module,
        1,
        2,
        torch.device("cpu"),
        torch.ones(2, 3),
        group=None,
        precision="fp32",
    )
    schedule = pipeline_schedule_type("1f1b")(
        stage,
        2,
        loss_fn=torch.nn.MSELoss(),
        scale_grads=False,
    )
    schedule._initialize_stage((), {})
    original_buffers = [info[0].buffer for info in stage.args_recv_info.values()]
    for buffer in original_buffers:
        with torch.no_grad():
            buffer.fill_(17)
        buffer.grad = torch.full_like(buffer, 23)
    gradients = [buffer.grad for buffer in original_buffers]

    def receive(index):
        buffer = stage.args_recv_info[index][0].buffer
        assert not buffer.requires_grad
        assert buffer is not original_buffers[index]
        buffer.fill_(index + 1)
        return []

    monkeypatch.setattr(stage, "get_fwd_recv_ops", receive)
    losses = []
    result = schedule.eval(target=torch.zeros(4, 2), losses=losses, return_outputs=True)
    with torch.no_grad():
        expected = module(torch.cat([torch.ones(2, 3), torch.full((2, 3), 2.0)]))
    torch.testing.assert_close(result, expected)
    assert len(losses) == 2
    for index, info in stage.args_recv_info.items():
        buffer = info[0].buffer
        assert buffer is original_buffers[index]
        assert buffer.requires_grad
        assert buffer.grad is gradients[index]
        torch.testing.assert_close(buffer, torch.full_like(buffer, 17))
        torch.testing.assert_close(buffer.grad, torch.full_like(buffer, 23))

# -*- coding: utf-8 -*-
# @Time : 2026/12/2 下午2:21
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Product loss rejection; CPU by default, explicitly isolated NPU opt-in."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from parascale.config import ParaScaleConfig  # noqa: E402
from parascale.runtime.backends.base import TrainingBackend  # noqa: E402
from parascale.runtime.backends.native import NativeTrainingBackend  # noqa: E402
from parascale.runtime.training import TrainEngine  # noqa: E402


@pytest.fixture
def device(monkeypatch):
    if os.environ.get("PARASCALE_TEST_LOSS_HEALTH_NPU") == "1":
        pytest.importorskip("torch_npu")
        assert torch.npu.is_available(), "NPU opt-in requires an available device"
        assert torch.npu.device_count() == 1, "expose exactly one NPU"
        assert not torch.cuda.is_available(), "NPU opt-in requires CUDA to be hidden"
        torch.npu.set_device(0)
        return torch.device("npu:0")
    # Explicit CPU execution even on hosts that happen to have an accelerator.
    from parascale.runtime.backends import devices

    monkeypatch.setattr(devices, "current_accelerator", lambda _torch: "cpu")
    return torch.device("cpu")


class TinyCE(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros((), device=device))

    def forward(self, x, **unused):
        return x + self.offset * x.new_tensor([[1., -1.]])


def ce(output, batch):
    return torch.nn.functional.cross_entropy(output, batch["labels"])


def batch(device, exceptional=False):
    logits = [[2e38, -2e38]] if exceptional else [[0., 0.]]
    return {"x": torch.tensor(logits, device=device),
            "labels": torch.tensor([1], device=device)}


@pytest.mark.parametrize("accumulation,bad_index", [(1, 0), (2, 0), (2, 1)])
def test_inf_ce_finite_grad_rejects_before_update(device, monkeypatch, accumulation, bad_index):
    model = TinyCE(device)
    probe_loss = ce(model(**batch(device, True)), batch(device, True))
    probe_grad, = torch.autograd.grad(probe_loss, model.offset)
    assert torch.isinf(probe_loss) and torch.isfinite(probe_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.1, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scheduler_before = scheduler.state_dict().copy()
    engine = TrainEngine(ParaScaleConfig(gradient_accumulation_steps=accumulation))
    saves = []
    monkeypatch.setattr(engine, "save_checkpoint", lambda *a, **k: saves.append(True))
    batches = [batch(device, index == bad_index) for index in range(accumulation)]
    with pytest.raises(FloatingPointError, match="nonfinite.*loss"):
        engine.fit(batches, max_steps=1, model=model, optimizer=optimizer,
                   scheduler=scheduler, loss_fn=ce, checkpoint_manager=object(), checkpoint_interval=1)
    assert model.offset.item() == 0 and not optimizer.state
    assert scheduler.state_dict() == scheduler_before
    assert engine.state.global_step == 0 and not engine.state.metrics_history and not saves
    # A later invalid microbatch may leave partial gradients, never reusable through this engine.
    for retry in (lambda: engine.step(optimizer),
                  lambda: engine.backward(model.offset * 0),
                  lambda: engine.fit(batches, max_steps=1, model=model, optimizer=optimizer, loss_fn=ce)):
        with pytest.raises(RuntimeError, match="aborted"):
            retry()
    assert model.offset.item() == 0 and not optimizer.state


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_loss_rejected_before_amp_or_backend(device, invalid):
    calls = []
    engine = TrainEngine(ParaScaleConfig())
    engine.precision = SimpleNamespace(backward=lambda loss: calls.append("amp"))
    engine.training_backend = SimpleNamespace(name="native", backward=lambda loss: calls.append("backward"))
    with pytest.raises(FloatingPointError, match="nonfinite.*loss"):
        engine.backward(torch.tensor(invalid, device=device, requires_grad=True))
    assert not calls


def test_aborted_engine_rejects_checkpoint_before_controller(device, monkeypatch):
    engine = TrainEngine(ParaScaleConfig())
    parameter = torch.tensor(1., device=device, requires_grad=True)
    engine.backward(parameter * 2)
    assert parameter.grad.item() == 2
    with pytest.raises(FloatingPointError, match="nonfinite.*loss"):
        engine.backward(parameter * float("nan"))
    calls = []
    def controller(*args, **kwargs):
        calls.append("controller")
        return SimpleNamespace(save=lambda *a, **k: calls.append("save"))
    monkeypatch.setattr("parascale.runtime.training.engine.CheckpointController", controller)
    with pytest.raises(RuntimeError, match="aborted"):
        engine.save_checkpoint(object(), step=0)
    assert not calls and engine.state.global_step == 0


@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("zero", [False, True])
def test_finite_and_zero_loss_preserve_updates(device, accumulation, zero):
    model, reference = TinyCE(device), TinyCE(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    expected_optimizer = torch.optim.SGD(reference.parameters(), lr=.1)
    loss_fn = (lambda output, unused: output.sum() * 0) if zero else ce
    batches = [batch(device) for _ in range(accumulation)]
    for item in batches:
        (loss_fn(reference(**item), item) / accumulation).backward()
    expected_optimizer.step()
    engine = TrainEngine(ParaScaleConfig(gradient_accumulation_steps=accumulation))
    state = engine.fit(batches, max_steps=1, model=model, optimizer=optimizer, loss_fn=loss_fn)
    torch.testing.assert_close(model.offset, reference.offset, rtol=0, atol=0)
    assert state.global_step == 1 and state.last_metrics["optimizer_updated"]
    assert torch.isfinite(torch.tensor(state.last_metrics["loss"]))


def test_checks_actual_normalized_backward_loss(device, monkeypatch):
    from parascale.runtime.training import step

    model = TinyCE(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    # Finite forward loss becomes nonfinite only after runtime normalization.
    monkeypatch.setattr(step, "global_normalization", lambda *a: (0., 1, None))
    engine = TrainEngine(ParaScaleConfig())
    with pytest.raises(FloatingPointError, match="nonfinite.*loss"):
        engine.fit([batch(device)], max_steps=1, model=model, optimizer=optimizer, loss_fn=ce)
    assert model.offset.item() == 0


def test_finite_loss_does_not_sanitize_nonfinite_gradients(device):
    class InvalidGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            return torch.full_like(grad, float("nan"))

    value = torch.tensor(1., device=device, requires_grad=True)
    engine = TrainEngine(ParaScaleConfig())
    engine.backward(InvalidGradient.apply(value))
    assert torch.isnan(value.grad)
    # Gradient-health policy is not silently added to the forward-loss guard.
    other = torch.tensor(1., device=device, requires_grad=True)
    engine.backward(other * 2)
    assert other.grad.item() == 2


def test_amp_scaling_overflow_still_skips_without_poisoning(device):
    parameter = torch.nn.Parameter(torch.tensor(0., device=device))
    optimizer = torch.optim.SGD([parameter], lr=.1)
    config = ParaScaleConfig(precision="fp16")
    backend = NativeTrainingBackend(optimizer=optimizer, config=config)
    engine = TrainEngine(config, training_backend=backend)
    scaler = (torch.npu.amp.GradScaler(init_scale=8.) if device.type == "npu"
              else torch.amp.GradScaler("cpu", init_scale=8.))
    assert scaler.is_enabled()
    engine.amp_scaler = scaler
    # Forward is finite zero; scaled backward overflows FP32.
    engine.backward(parameter * 1e38)
    assert torch.isinf(parameter.grad)
    assert engine.step(optimizer) is False
    assert parameter.item() == 0 and scaler.get_scale() == 4.
    engine.backward(parameter * 1.)
    assert engine.step(optimizer) is True
    assert parameter.item() == pytest.approx(-.1)


@pytest.mark.parametrize("backend,zero_stage", [("native_ddp", 0), ("fsdp", 0), ("deepspeed", 0), ("native", 1)])
@pytest.mark.parametrize("local_bad,remote_bad", [(False, False), (False, True), (True, False)])
def test_default_group_consensus_precedes_backward(device, monkeypatch, backend, zero_stage, local_bad, remote_bad):
    import torch.distributed as dist

    events = []
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    def reduce(flag, op=None, **kwargs):
        assert flag.device == device and flag.numel() == 1
        assert op == dist.ReduceOp.MIN and kwargs.get("group") is None
        events.append("consensus")
        if remote_bad:
            flag.zero_()
    monkeypatch.setattr(dist, "all_reduce", reduce)
    engine = TrainEngine(ParaScaleConfig(zero_stage=zero_stage))
    engine.training_backend = SimpleNamespace(name=backend, backward=lambda loss: events.append("backward"))
    loss = torch.tensor(float("nan") if local_bad else 0., device=device, requires_grad=True)
    if local_bad or remote_bad:
        with pytest.raises(FloatingPointError, match="nonfinite.*loss"):
            engine.backward(loss)
        assert events == ["consensus"]
    else:
        engine.backward(loss)
        assert events == ["consensus", "backward"]


def test_helper_keeps_no_torch_and_opaque_mock_compatibility():
    code = '''
import builtins
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("loss helper imported torch")
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
from parascale.runtime.training.loss_health import require_finite_loss
for loss in (0., 2., object()):
    require_finite_loss(loss, "native")
try:
    require_finite_loss(float("nan"), "native")
except FloatingPointError:
    pass
else:
    raise AssertionError("nonfinite scalar accepted")
'''
    subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=30,
                   cwd=Path(__file__).resolve().parents[1],
                   env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


@pytest.mark.parametrize("bad_index", [None, 0, 1])
def test_managed_accumulation_checks_before_backend_backward_or_step(device, monkeypatch, bad_index):
    from parascale.runtime.training import accumulation, loss_health

    events = []
    original = loss_health.require_finite_loss
    # Observe the real guard without an actual DeepSpeed installation or group.
    def check(loss, name, **kwargs):
        events.append(("check", float(loss.detach().cpu())))
        original(loss, name, **kwargs)
    monkeypatch.setattr("parascale.runtime.training.engine.require_finite_loss", check)
    monkeypatch.setattr(accumulation, "global_normalization", lambda *a: (2., 1, None))

    class ManagedBackend(TrainingBackend):
        name = "deepspeed"
        manages_gradient_accumulation = True
        micro_steps = 0

        def backward(self, loss):
            events.append(("backward", float(loss.detach().cpu())))
            (loss / 2).backward()

        def step(self, optimizer=None):
            self.micro_steps += 1
            events.append(("step", self.micro_steps))
            return super().step(optimizer) if self.micro_steps == 2 else False

    model = TinyCE(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    config = ParaScaleConfig(training_backend="deepspeed", gradient_accumulation_steps=2)
    backend = ManagedBackend(model, optimizer, config)
    engine = TrainEngine(config, training_backend=backend)
    batches = [batch(device, index == bad_index) for index in range(2)]
    def run():
        return engine.fit(batches, max_steps=1, model=model, optimizer=optimizer, loss_fn=ce)
    if bad_index is None:
        assert run().global_step == 1
        assert [name for name, _ in events] == ["check", "backward", "step"] * 2
        # Validate the managed-backend loss (after GAS compensation), not loss / 2.
        assert events[0][1] == pytest.approx(.69314718)
        assert model.offset.item() == pytest.approx(-.1)
    else:
        with pytest.raises(FloatingPointError, match="nonfinite.*loss"):
            run()
        assert [name for name, _ in events] == ["check", "backward", "step"] * bad_index + ["check"]
        assert model.offset.item() == 0 and engine.state.global_step == 0

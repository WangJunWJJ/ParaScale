# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Device routing and AMP ownership without accelerator hardware."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from parascale.runtime.training.precision import PrecisionController


def _controller(backend="native", precision="fp16"):
    engine = SimpleNamespace(
        config=SimpleNamespace(
            training_backend=backend, precision=precision, grad_clip_norm=0.5,
        ),
        amp_scaler=None,
        training_backend=SimpleNamespace(clip_gradients=Mock()),
    )
    return PrecisionController(engine)


@pytest.fixture
def fake_torch(monkeypatch):
    scaler = Mock()
    scaler.is_enabled.return_value = True
    scaler.state_dict.return_value = {"scale": 128.0}
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, amp=SimpleNamespace(GradScaler=Mock(return_value=scaler))),
        npu=SimpleNamespace(is_available=lambda: True, amp=SimpleNamespace(GradScaler=Mock(return_value=scaler))),
        bfloat16="bf16", float16="fp16",
        autocast=Mock(side_effect=lambda **_: nullcontext()),
        is_autocast_enabled=Mock(return_value=True),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch, scaler


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_npu_autocast_uses_requested_dtype(fake_torch, backend, precision):
    torch, _ = fake_torch
    controller = _controller(backend, precision)
    with controller.autocast_context():
        pass
    torch.autocast.assert_called_once_with(device_type="npu", dtype=precision)


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
def test_npu_scaler_setup_and_checkpoint_state(fake_torch, backend):
    torch, scaler = fake_torch
    controller = _controller(backend)
    controller.load_state_dict({"amp_scaler": {"scale": 64.0}})
    controller.setup_scaler()
    controller.setup_scaler()
    assert controller.engine.amp_scaler is scaler
    torch.npu.amp.GradScaler.assert_called_once_with()
    torch.cuda.amp.GradScaler.assert_not_called()
    scaler.load_state_dict.assert_called_once_with({"scale": 64.0})
    assert controller.state_dict() == {"amp_scaler": {"scale": 128.0}}


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
@pytest.mark.parametrize("scale_after,updated", [(64.0, False), (128.0, True), (256.0, True)])
def test_scaler_backward_clip_step_and_overflow_contract(fake_torch, backend, scale_after, updated):
    _, scaler = fake_torch
    controller = _controller(backend)
    controller.engine.amp_scaler = scaler
    loss, optimizer = Mock(), Mock()
    calls = Mock()
    calls.attach_mock(scaler, "scaler")
    calls.attach_mock(controller.engine.training_backend.clip_gradients, "clip")
    calls.attach_mock(optimizer, "optimizer")
    scaler.get_scale.side_effect = [128.0, scale_after]
    assert controller.backward(loss) is True
    scaler.scale.assert_called_once_with(loss)
    scaler.scale.return_value.backward.assert_called_once_with()
    calls.reset_mock()
    assert controller.step(optimizer) is True
    assert controller.optimizer_updated is updated
    assert [call[0] for call in calls.mock_calls] == [
        "scaler.unscale_", "clip", "scaler.get_scale", "scaler.step",
        "scaler.update", "scaler.get_scale", "optimizer.zero_grad",
    ]
    controller.engine.training_backend.clip_gradients.assert_called_once_with(0.5, optimizer)


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
@pytest.mark.parametrize("entrypoint", ["controller", "engine"])
def test_default_step_uses_backend_optimizer(fake_torch, backend, entrypoint):
    from parascale.runtime.training.engine import TrainEngine

    _, scaler = fake_torch
    controller = _controller(backend)
    controller.engine.amp_scaler = scaler
    controller.engine.precision = controller
    optimizer = Mock()
    controller.engine.training_backend.optimizer = optimizer
    scaler.get_scale.return_value = 128.0
    if entrypoint == "engine":
        assert TrainEngine.step(controller.engine) is True
    else:
        assert controller.step() is True
    scaler.unscale_.assert_called_once_with(optimizer)
    scaler.step.assert_called_once_with(optimizer)
    scaler.update.assert_called_once_with()
    optimizer.zero_grad.assert_called_once_with()
    assert controller.optimizer_updated is True


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
def test_explicit_optimizer_wins_over_backend_optimizer(fake_torch, backend):
    _, scaler = fake_torch
    controller = _controller(backend)
    controller.engine.amp_scaler = scaler
    bound, explicit = Mock(), Mock()
    controller.engine.training_backend.optimizer = bound
    scaler.get_scale.return_value = 128.0
    assert controller.step(explicit) is True
    scaler.step.assert_called_once_with(explicit)
    explicit.zero_grad.assert_called_once_with()
    bound.zero_grad.assert_not_called()


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
def test_no_optimizer_preserves_no_update_contract(fake_torch, backend):
    _, scaler = fake_torch
    controller = _controller(backend)
    controller.engine.amp_scaler = scaler
    controller.engine.training_backend.optimizer = None
    controller.optimizer_updated = True
    assert controller.step() is True
    assert controller.optimizer_updated is False
    scaler.step.assert_not_called()
    scaler.update.assert_not_called()


@pytest.mark.parametrize("backend", ["deepspeed", "fsdp"])
def test_backend_owned_amp_is_not_overridden(fake_torch, backend):
    torch, scaler = fake_torch
    controller = _controller(backend)
    controller.setup_scaler()
    with controller.autocast_context():
        pass
    assert controller.engine.amp_scaler is None
    controller.engine.amp_scaler = scaler
    assert controller.backward(Mock()) is False
    assert controller.step(Mock()) is False
    torch.autocast.assert_not_called()
    torch.npu.amp.GradScaler.assert_not_called()
    scaler.scale.assert_not_called()
    scaler.step.assert_not_called()


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_cpu_does_not_enable_amp(fake_torch, monkeypatch, precision):
    torch, _ = fake_torch
    torch.npu.is_available = lambda: False
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    controller = _controller(precision=precision)
    controller.setup_scaler()
    with controller.autocast_context():
        pass
    assert controller.engine.amp_scaler is None
    torch.autocast.assert_not_called()
    torch.npu.amp.GradScaler.assert_not_called()


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_cuda_keeps_existing_amp_routing(fake_torch, precision):
    torch, scaler = fake_torch
    torch.cuda.is_available = lambda: True
    controller = _controller(precision=precision)
    controller.setup_scaler()
    with controller.autocast_context():
        pass
    torch.autocast.assert_called_once_with(device_type="cuda", dtype=precision)
    assert controller.engine.amp_scaler is (scaler if precision == "fp16" else None)
    torch.npu.amp.GradScaler.assert_not_called()


def test_npu_bf16_and_fp32_do_not_create_scaler(fake_torch):
    torch, _ = fake_torch
    for precision in ("bf16", "fp32"):
        controller = _controller("ascend_native", precision)
        controller.setup_scaler()
        assert controller.engine.amp_scaler is None
    torch.npu.amp.GradScaler.assert_not_called()


@pytest.mark.parametrize("failure", ["missing", "disabled", "raises"])
def test_npu_scaler_cannot_silently_disable_fp16(fake_torch, failure):
    torch, scaler = fake_torch
    if failure == "missing":
        torch.npu.amp = SimpleNamespace()
    elif failure == "disabled":
        scaler.is_enabled.return_value = False
    else:
        torch.npu.amp.GradScaler.side_effect = RuntimeError("unsupported")
    with pytest.raises(RuntimeError, match="NPU.*scaler"):
        _controller().setup_scaler()


@pytest.mark.parametrize("failure", ["raises", "disabled"])
def test_npu_autocast_failure_is_explicit(fake_torch, failure):
    torch, _ = fake_torch
    if failure == "raises":
        torch.autocast.side_effect = RuntimeError("unsupported autocast")
    else:
        torch.is_autocast_enabled.return_value = False
    with pytest.raises(RuntimeError, match="NPU.*autocast"):
        with _controller().autocast_context():
            pass

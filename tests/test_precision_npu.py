# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Real single-NPU AMP dtype and scaler checks, with lazy hardware setup."""

import copy
import importlib
import importlib.util
from types import SimpleNamespace

import pytest


@pytest.fixture
def npu_torch():
    for name in ("torch", "torch_npu"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"real NPU precision test requires {name}")
    torch = importlib.import_module("torch")
    importlib.import_module("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no available NPU for precision validation")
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
    try:
        yield torch
    finally:
        torch.npu.synchronize()
        restore_rng_state(original, torch)


def _controller(torch, backend, precision):
    from parascale.runtime.backends.base import TrainingBackend
    from parascale.runtime.training.precision import PrecisionController

    model = torch.nn.Linear(4, 2, device="npu:0", dtype=torch.float32)
    with torch.no_grad():
        model.weight.fill_(0.01)
        model.bias.fill_(0.01)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    config = SimpleNamespace(
        training_backend=backend, precision=precision, grad_clip_norm=0.01,
    )
    engine = SimpleNamespace(
        config=config, amp_scaler=None,
        training_backend=TrainingBackend(model, optimizer, config),
    )
    return PrecisionController(engine), model, optimizer


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
def test_npu_linear_output_has_requested_dtype(npu_torch, backend, precision):
    torch = npu_torch
    controller, model, _ = _controller(torch, backend, precision)
    controller.setup_scaler()
    inputs = torch.ones(2, 4, device="npu:0", dtype=torch.float32)
    with controller.autocast_context():
        output = model(inputs)
    expected = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    assert output.device.type == "npu"
    assert output.dtype == expected[precision]
    assert torch.isfinite(output).all().item()
    assert model.weight.dtype == torch.float32
    scaler = controller.engine.amp_scaler
    if precision == "fp16":
        assert isinstance(scaler, torch.npu.amp.GradScaler)
        assert scaler.is_enabled()
    else:
        assert scaler is None


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
def test_npu_fp16_scaler_updates_clips_and_roundtrips(npu_torch, tmp_path, backend):
    torch = npu_torch
    controller, model, optimizer = _controller(torch, backend, "fp16")
    controller.setup_scaler()
    scaler = controller.engine.amp_scaler
    assert scaler is not None and scaler.is_enabled()
    initial = controller.state_dict()
    initial["amp_scaler"]["scale"] = 128.0
    initial["amp_scaler"]["growth_interval"] = 1
    controller.load_state_dict(initial)
    controller.setup_scaler()
    before = model.weight.detach().clone()
    inputs = torch.ones(2, 4, device="npu:0", dtype=torch.float32)
    with controller.autocast_context():
        output = model(inputs)
    assert output.dtype == torch.float16
    loss = output.float().square().mean()
    assert controller.backward(loss)
    assert model.weight.grad is not None
    assert torch.isfinite(model.weight.grad).all().item()
    scale_before = scaler.get_scale()
    assert controller.step(optimizer)
    torch.npu.synchronize()
    assert controller.optimizer_updated
    assert not torch.equal(before, model.weight)
    # A clipped step cannot move any weight by more than lr * max_norm.
    assert (model.weight - before).abs().max().item() <= 0.1 * 0.01 + 1e-7
    assert scaler.get_scale() == scale_before * scaler.get_growth_factor()
    assert all(parameter.grad is None or not parameter.grad.any().item()
               for parameter in model.parameters())

    saved = copy.deepcopy(controller.state_dict())
    path = tmp_path / "npu_precision.pt"
    torch.save({
        "precision": saved,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    restored, restored_model, restored_optimizer = _controller(torch, backend, "fp16")
    restored_model.load_state_dict(payload["model"])
    restored_optimizer.load_state_dict(payload["optimizer"])
    restored.load_state_dict(payload["precision"])
    assert restored.engine.amp_scaler is None
    restored.setup_scaler()
    loaded_scaler = restored.engine.amp_scaler
    assert loaded_scaler.is_enabled()
    assert restored.state_dict() == saved
    restored.setup_scaler()
    assert restored.engine.amp_scaler is loaded_scaler
    assert restored.state_dict() == saved

    losses = []
    for active, network in ((controller, model), (restored, restored_model)):
        with active.autocast_context():
            output = network(inputs)
        assert output.dtype == torch.float16
        loss = output.float().square().mean()
        losses.append(loss.detach().cpu())
        assert active.backward(loss)
        assert active.step()  # Resolve the optimizer bound to the backend.
        assert active.optimizer_updated
    torch.npu.synchronize()
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(expected, restored_model.state_dict()[name], rtol=0, atol=0)
    expected_optimizer = optimizer.state_dict()
    actual_optimizer = restored_optimizer.state_dict()
    assert expected_optimizer["param_groups"] == actual_optimizer["param_groups"]
    assert expected_optimizer["state"].keys() == actual_optimizer["state"].keys()
    for key, state in expected_optimizer["state"].items():
        torch.testing.assert_close(
            state["momentum_buffer"], actual_optimizer["state"][key]["momentum_buffer"],
            rtol=0, atol=0,
        )
    assert controller.state_dict() == restored.state_dict()


@pytest.mark.parametrize("backend", ["native", "native_ddp", "ascend_native"])
def test_npu_fp16_overflow_skips_update_and_next_finite_step_recovers(npu_torch, backend):
    torch = npu_torch
    controller, model, optimizer = _controller(torch, backend, "fp16")
    controller.setup_scaler()
    scaler = controller.engine.amp_scaler
    assert scaler is not None and scaler.is_enabled()
    initial = controller.state_dict()
    initial["amp_scaler"]["scale"] = 128.0
    initial["amp_scaler"]["growth_interval"] = 1
    controller.load_state_dict(initial)
    controller.setup_scaler()
    inputs = torch.ones(2, 4, device="npu:0", dtype=torch.float32)
    before = copy.deepcopy(model.state_dict())
    with controller.autocast_context():
        output = model(inputs)
    assert output.dtype == torch.float16
    assert controller.backward(output.float().square().mean())
    model.weight.grad.fill_(float("inf"))
    assert torch.isinf(model.weight.grad).all().item()
    scale_before = scaler.get_scale()
    assert controller.step()
    torch.npu.synchronize()
    assert controller.optimizer_updated is False
    assert scaler.get_scale() == scale_before * scaler.get_backoff_factor()
    assert scaler.get_scale() < scale_before
    assert not optimizer.state  # SGD momentum must not be created on a skipped step.
    for name, expected in before.items():
        torch.testing.assert_close(expected, model.state_dict()[name], rtol=0, atol=0)
    assert all(parameter.grad is None or not parameter.grad.any().item()
               for parameter in model.parameters())

    with controller.autocast_context():
        output = model(inputs)
    assert output.dtype == torch.float16
    assert controller.backward(output.float().square().mean())
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
               for parameter in model.parameters())
    scale_before = scaler.get_scale()
    assert controller.step()
    torch.npu.synchronize()
    assert controller.optimizer_updated is True
    assert scaler.get_scale() == scale_before * scaler.get_growth_factor()
    assert not torch.equal(before["weight"], model.weight)
    assert optimizer.state
    assert all(parameter.grad is None or not parameter.grad.any().item()
               for parameter in model.parameters())

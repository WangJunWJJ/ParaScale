# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Real single-NPU reference PTQ/QAT conversion and artifact roundtrips."""

import pytest


@pytest.fixture
def npu_torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu", reason="real quantization tests require torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no available NPU for reference quantization")
    if torch.npu.device_count() != 1:
        pytest.fail("isolate exactly one NPU with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    probe = torch.ones(1, device="npu:0")
    assert probe.device.type == "npu"
    with torch.random.fork_rng(devices=[0], device_type="npu"):
        torch.manual_seed(12)
        try:
            yield torch
        finally:
            torch.npu.synchronize()


@pytest.mark.parametrize("mode", ["ptq", "qat"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("architecture", ["linear", "mlp"])
def test_npu_reference_conversion_and_export(npu_torch, tmp_path, mode, bits, architecture):
    torch = npu_torch
    from parascale.quantization import (
        PostTrainingQuantization,
        QuantizationAwareTraining,
        QuantizationConfig,
        QuantizedLinear,
        load_quantized_model,
    )

    device = torch.device("npu:0")
    source = torch.nn.Linear(5, 3)
    if architecture == "mlp":
        source = torch.nn.Sequential(source, torch.nn.ReLU(), torch.nn.Linear(3, 2))
    source.to(device).eval()
    source_state = {name: value.detach().clone() for name, value in source.state_dict().items()}
    inputs = torch.randn(4, 5, device=device)
    config = QuantizationConfig(mode=mode, bits=bits)
    controller = (PostTrainingQuantization if mode == "ptq" else QuantizationAwareTraining)(
        source, config,
    )
    prepared = controller.prepare()
    if mode == "ptq":
        controller.calibrate([inputs])
    else:
        before = [parameter.detach().clone() for parameter in prepared.parameters()]
        optimizer = torch.optim.SGD(prepared.parameters(), lr=0.1)
        loss = prepared(inputs).square().mean()
        assert loss.device == device and torch.isfinite(loss).item()
        loss.backward()
        gradients = [parameter.grad for parameter in prepared.parameters() if parameter.grad is not None]
        assert gradients and any(gradient.abs().sum().item() > 0 for gradient in gradients)
        assert all(gradient.device == device and torch.isfinite(gradient).all().item()
                   for gradient in gradients)
        optimizer.step()
        assert any(not torch.equal(old, parameter)
                   for old, parameter in zip(before, prepared.parameters()))
        controller.freeze_observer()
    with torch.no_grad():
        expected = prepared(inputs)
        converted = controller.convert()
        actual = converted(inputs)
    assert expected.device == actual.device == device
    assert torch.isfinite(expected).all().item() and torch.isfinite(actual).all().item()
    torch.testing.assert_close(actual, expected)
    layers = [module for module in converted.modules() if isinstance(module, QuantizedLinear)]
    assert len(layers) == (1 if architecture == "linear" else 2)
    for layer in layers:
        assert layer.packed_weight.device == device
        assert layer.packed_weight.dtype == (torch.uint8 if bits == 4 else torch.int8)
        count = layer.in_features * layer.out_features
        assert layer.packed_weight.numel() == ((count + 1) // 2 if bits == 4 else count)
    path = tmp_path / f"{mode}{bits}-{architecture}.pt"
    controller.export(path)
    loaded, _, _ = load_quantized_model(path, source)
    for model in (prepared, converted, loaded):
        assert all(value.device == device for value in (*model.parameters(), *model.buffers()))
    with torch.no_grad():
        restored_output = loaded(inputs)
    assert restored_output.device == device and torch.isfinite(restored_output).all().item()
    torch.testing.assert_close(restored_output, actual)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, source_state[name], rtol=0, atol=0)
    torch.npu.synchronize()

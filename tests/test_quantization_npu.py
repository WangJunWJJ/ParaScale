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


@pytest.mark.parametrize("bits", [4, 8])
def test_npu_extreme_asymmetric_qparams_remain_finite(npu_torch, bits):
    torch = npu_torch
    from parascale.quantization import QuantizationConfig
    from parascale.quantization.utils import calculate_scale_zero_point

    config = QuantizationConfig(bits=bits, scheme="asymmetric", per_channel=True)
    low = torch.tensor([-3e38, -2e38, -1.3, 0.0])
    high = torch.tensor([3e38, 2e38, 7.1, 0.0])
    expected_scale, expected_zp = calculate_scale_zero_point(low, high, config)
    scale, zp = calculate_scale_zero_point(low.npu(), high.npu(), config)
    assert scale.device.type == zp.device.type == "npu"
    assert torch.isfinite(scale).all().item() and (scale > 0).all().item()
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=2e-7, atol=0)
    torch.testing.assert_close(zp.cpu(), expected_zp, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["ptq", "qat"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("architecture", ["linear", "mlp"])
@pytest.mark.parametrize("bias", [False, True])
def test_npu_reference_conversion_and_export(
    npu_torch, tmp_path, mode, bits, architecture, bias
):
    torch = npu_torch
    from parascale.quantization import (
        PostTrainingQuantization,
        QuantizationAwareTraining,
        QuantizationConfig,
        QuantizedLinear,
        load_quantized_model,
    )

    device = torch.device("npu:0")
    source = torch.nn.Linear(5, 3, bias=bias)
    if architecture == "mlp":
        source = torch.nn.Sequential(
            source, torch.nn.ReLU(), torch.nn.Linear(3, 2, bias=bias)
        )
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
        weights = [layer.weight for layer in prepared.modules()
                   if hasattr(layer, "weight_fake_quant")]
        assert weights
        before = [weight.detach().clone() for weight in weights]
        optimizer = torch.optim.SGD(prepared.parameters(), lr=0.1)
        loss = prepared(inputs).square().mean()
        assert loss.device == device and torch.isfinite(loss).item()
        loss.backward()
        gradients = [parameter.grad for parameter in prepared.parameters() if parameter.grad is not None]
        assert gradients and any(gradient.abs().sum().item() > 0 for gradient in gradients)
        assert all(gradient.device == device and torch.isfinite(gradient).all().item()
                   for gradient in gradients)
        for weight in weights:
            assert weight.grad is not None
            assert weight.grad.abs().sum().item() > 0
        optimizer.step()
        assert all(not torch.equal(old, weight) for old, weight in zip(before, weights))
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


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("per_channel", [False, True])
def test_npu_fake_quant_clipping_and_weight_gradient_match_cpu(
    npu_torch, bits, per_channel
):
    torch = npu_torch
    from parascale.quantization import QuantizationConfig
    from parascale.quantization.fake_quantize import FakeQuantize

    config = QuantizationConfig(bits=bits, per_channel=per_channel)
    cpu = FakeQuantize(config)
    calibration = torch.tensor([[-1.0, 1.0], [-2.0, 2.0]])
    cpu(calibration)
    cpu.enable_observer(False)
    npu = FakeQuantize(config)
    npu.load_state_dict(cpu.state_dict())
    npu = npu.to("npu:0")
    qmin, qmax = config.get_qmin_qmax()
    codes = torch.tensor([
        qmin - 2.0, qmin - 0.6, qmin, qmin + 0.4, -0.5,
        0.0, 0.5, qmax - 0.4, qmax, qmax + 0.6, qmax + 2.0,
    ])
    scales = cpu.scale.reshape(-1, 1)
    values = (codes.unsqueeze(0).expand(2, -1) * scales).requires_grad_()
    device_values = values.detach().to("npu:0").requires_grad_()
    expected = cpu(values)
    actual = npu(device_values)
    expected.sum().backward()
    actual.sum().backward()
    assert actual.device.type == device_values.grad.device.type == "npu"
    torch.testing.assert_close(actual.cpu(), expected.detach(), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(device_values.grad.cpu(), values.grad, rtol=0, atol=0)
    assert torch.count_nonzero(values.grad).item() > 0
    assert torch.count_nonzero(values.grad == 0).item() > 0

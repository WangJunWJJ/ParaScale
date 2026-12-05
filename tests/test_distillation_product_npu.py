# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Bounded native FP32 KD product checks; opt in to isolated real NPU runs.

Set PARASCALE_TEST_DISTILLATION_NPU=1 with one visible NPU for qualification.
These small random Llama fixtures are correctness tests, not quality evidence.
"""

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from parascale.distillation import OnlineDistillationLoss  # noqa: E402
from parascale.runtime.distillation import _load_teacher  # noqa: E402
from parascale.runtime.train_runner import run_train_from_config  # noqa: E402
from parascale.workloads import build_training_components  # noqa: E402
from tests.test_causal_lm_workload import configuration, prepare  # noqa: E402
from tests.test_causal_lm_workload import model_path as model_path  # noqa: E402


@pytest.fixture(params=["cpu", "npu"])
def device(request):
    if request.param == "npu":
        if os.environ.get("PARASCALE_TEST_DISTILLATION_NPU") != "1":
            pytest.skip("set PARASCALE_TEST_DISTILLATION_NPU=1 on an isolated NPU")
        pytest.importorskip("torch_npu")
        assert torch.npu.is_available(), "NPU qualification must not fall back"
        assert not torch.cuda.is_available(), "native auto-selection requires NPU-only visibility"
        torch.npu.set_device(0)
        return torch.device("npu:0")
    if torch.cuda.is_available() or (
        hasattr(torch, "npu") and torch.npu.is_available()
    ):
        pytest.skip("CPU product case requires CPU-only environment")
    return torch.device("cpu")


def test_native_fp32_teacher_rng_training_and_resume(
    tmp_path, model_path, capsys, device, monkeypatch
):
    corpus = prepare(tmp_path, model_path, capsys)
    teacher_config = configuration(model_path, corpus, tmp_path / "teacher-unused")
    teacher_config["model"]["attention_backend"] = "eager"
    teacher, _, _, _ = build_training_components(teacher_config)
    checkpoint = tmp_path / "teacher.pt"
    torch.save(teacher.state_dict(), checkpoint)
    teacher_spec = {"config": teacher_config, "checkpoint": str(checkpoint)}
    student, _, _, _ = build_training_components(teacher_config)
    cpu_before = torch.get_rng_state()
    accelerator_before = torch.npu.get_rng_state(0) if device.type == "npu" else None
    restored, _ = _load_teacher(student, teacher_spec, device=device)
    assert torch.equal(cpu_before, torch.get_rng_state())
    if accelerator_before is not None:
        assert torch.equal(accelerator_before, torch.npu.get_rng_state(0))
    for name, value in teacher.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])

    observed = []
    original = OnlineDistillationLoss.__call__

    def checked_call(self, output, batch):
        assert output.logits.device == device
        before = {name: value.detach().cpu().clone() for name, value in self.teacher.state_dict().items()}
        loss = original(self, output, batch)
        assert all(p.device == device and p.dtype == torch.float32 for p in self.teacher.parameters())
        assert not self.teacher.training
        assert all(not p.requires_grad and p.grad is None for p in self.teacher.parameters())
        for name, value in self.teacher.state_dict().items():
            assert torch.equal(before[name], value.cpu())
        observed.append(float(loss.detach().cpu()))
        return loss

    monkeypatch.setattr(OnlineDistillationLoss, "__call__", checked_call)
    if device.type == "npu":
        from parascale.runtime import train_runner

        build_objective = train_runner.build_distillation_objective

        def checked_builder(*args, **kwargs):
            assert torch.device(kwargs.get("device", "cpu")) == device, (
                "pre-placement product caller must pass its resolved NPU device"
            )
            return build_objective(*args, **kwargs)

        monkeypatch.setattr(train_runner, "build_distillation_objective", checked_builder)
    config = configuration(model_path, corpus, tmp_path / "student")
    config["model"]["attention_backend"] = "eager"
    config["distillation"] = {"enabled": True, "task": "causal_lm", "teacher": teacher_spec}
    result = run_train_from_config(config)
    assert result["global_step"] == 2 and len(observed) == 2
    payload = torch.load(Path(result["checkpoint"]).parent / "backend_state.pt",
                         map_location="cpu", weights_only=True)
    backend = payload["backend_state"]
    assert backend["backend"] == "native"
    assert not any("teacher" in name for name in backend["model_state_dict"])
    assert any(not torch.equal(value, student.state_dict()[name])
               for name, value in backend["model_state_dict"].items())
    resumed = run_train_from_config(config, resume_step=2)
    assert resumed["global_step"] == 4 and len(observed) == 4


def test_npu_loss_gradient_matches_cpu_reference(device):
    if device.type != "npu":
        pytest.skip("NPU parity case")
    from parascale.distillation import DistillationConfig, distillation_loss

    generator = torch.Generator().manual_seed(13)
    s = torch.randn(2, 5, 17, generator=generator, requires_grad=True)
    t = torch.randn(2, 5, 17, generator=generator)
    labels = torch.tensor([[1, 2, 3, -100, 5], [2, 3, 4, 5, 6]])
    mask = torch.tensor([[1, 1, 1, 1, 0], [0, 1, 1, 1, 1]])
    config = DistillationConfig(task="causal_lm", alpha=0.6, temperature=2.0)
    expected = distillation_loss(s, t, labels=labels, attention_mask=mask, config=config)
    expected.total.backward()
    actual_s = s.detach().to(device).requires_grad_()
    actual = distillation_loss(actual_s, t.to(device), labels=labels.to(device),
                               attention_mask=mask.to(device), config=config)
    actual.total.backward()
    assert actual.valid_count == expected.valid_count
    for name in ("total", "hard_loss", "soft_loss"):
        torch.testing.assert_close(getattr(actual, name).cpu(), getattr(expected, name), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_s.grad.cpu(), s.grad, rtol=1e-5, atol=1e-6)

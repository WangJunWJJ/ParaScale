# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Mathematical parity and bounded host scalar extraction for distillation."""

import pytest

torch = pytest.importorskip("torch")
from parascale.distillation import (  # noqa: E402
    DistillationConfig,
    OnlineDistillationLoss,
    distillation_loss,
)


@pytest.mark.parametrize("task", ["classification", "causal_lm"])
@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("temperature", [1.0, 2.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_loss_and_gradients_match_independent_reference(task, alpha, temperature, dtype):
    generator = torch.Generator().manual_seed(74)
    shape = (2, 5, 7) if task == "causal_lm" else (5, 7)
    student = torch.randn(shape, generator=generator).to(dtype).requires_grad_()
    teacher = torch.randn(shape, generator=generator).to(dtype).requires_grad_()
    labels = torch.arange(student.numel() // 7).reshape(shape[:-1]) % 7
    labels.flatten()[1] = -100
    mask = torch.ones_like(labels)
    mask.flatten()[-1] = 0
    config = DistillationConfig(task=task, alpha=alpha, temperature=temperature)
    result = distillation_loss(student, teacher, labels=labels, attention_mask=mask, config=config)
    s, t, targets = student, teacher.detach(), labels
    valid = (labels != -100) & mask.bool()
    if task == "causal_lm":
        s, t, targets = s[:, :-1], t[:, :-1], labels[:, 1:]
        valid = valid[:, 1:] & mask[:, :-1].bool()
    s, t = s[valid].float(), t[valid].float()
    hard = torch.nn.functional.cross_entropy(s, targets[valid]) if alpha < 1 else s.new_zeros(())
    soft = s.new_zeros(())
    if alpha > 0:
        log_s, log_t = (s / temperature).log_softmax(-1), (t / temperature).log_softmax(-1)
        soft = (log_t.exp() * (log_t - log_s)).sum(-1).mean() * temperature**2
    expected = (1 - alpha) * hard + alpha * soft
    for actual, reference in ((result.total, expected), (result.hard_loss, hard), (result.soft_loss, soft)):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    actual_grad = torch.autograd.grad(result.total, student, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, student)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    assert teacher.grad is None and result.valid_count == int(valid.sum())


def test_fp32_validation_batches_boolean_host_reads(monkeypatch):
    original = torch.Tensor.__bool__
    reads = []

    def boolean(tensor):
        reads.append(tensor.shape)
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "__bool__", boolean)
    distillation_loss(torch.randn(2, 4, 7), torch.randn(2, 4, 7),
                      labels=torch.ones(2, 4, dtype=torch.long),
                      attention_mask=torch.ones(2, 4),
                      config=DistillationConfig(task="causal_lm"))
    assert len(reads) <= 5, "avoid repeated per-tensor finite scalar reads"


def test_online_metrics_do_not_extract_three_separate_scalars(monkeypatch):
    student, teacher = torch.nn.Linear(3, 4), torch.nn.Linear(3, 4)
    objective = OnlineDistillationLoss(student, teacher, DistillationConfig(input_keys=["input"]))
    batch = {"input": torch.randn(2, 3), "labels": torch.tensor([1, 2])}
    output = student(batch["input"])
    reference = distillation_loss(output, teacher(batch["input"]), labels=batch["labels"])
    original = torch.Tensor.item
    calls = []

    def item(tensor, *args):
        calls.append(tensor.dtype)
        return original(tensor, *args)

    monkeypatch.setattr(torch.Tensor, "item", item)
    actual = objective(output, batch)
    assert calls == [torch.int64], "only the valid-position count needs item()"
    torch.testing.assert_close(actual, reference.total, rtol=0, atol=0)
    for name in ("total", "hard_loss", "soft_loss"):
        assert objective.last_metrics[name] == float(getattr(reference, name).detach())
    assert objective.last_metrics["valid_count"] == 2
    actual_grad = torch.autograd.grad(actual, student.weight, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(reference.total, student.weight)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("source", ["student", "teacher"])
def test_masked_nonfinite_inputs_still_rejected(alpha, source):
    s, t = torch.zeros(2, 3), torch.zeros(2, 3)
    (s if source == "student" else t)[1, 0] = float("nan")
    with pytest.raises(ValueError, match=f"{source}_logits must be finite"):
        distillation_loss(s, t, labels=torch.tensor([0, -100]),
                          config=DistillationConfig(alpha=alpha))


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("source", ["student", "teacher"])
def test_finite_float64_narrowing_overflow_still_rejected(alpha, source):
    s, t = torch.zeros(2, 3, dtype=torch.float64), torch.zeros(2, 3, dtype=torch.float64)
    (s if source == "student" else t)[0, 0] = 1e100
    with pytest.raises(ValueError, match="representable in FP32"):
        distillation_loss(s, t, labels=torch.tensor([0, 1]), config=DistillationConfig(alpha=alpha))


def test_finite_loss_terms_overflow_still_rejected():
    s = torch.tensor([[3e38, -3e38]])
    with pytest.raises(ValueError, match="hard_loss.*not finite"):
        distillation_loss(s, torch.zeros_like(s), labels=torch.tensor([1]),
                          config=DistillationConfig(alpha=0))

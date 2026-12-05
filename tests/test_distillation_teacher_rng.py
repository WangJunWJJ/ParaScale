# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Teacher construction isolation and unchanged product gates."""

import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from parascale.runtime import distillation  # noqa: E402


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("family,index", [("cpu", None), ("cuda", None), ("cuda", 3), ("npu", None), ("npu", 3)])
def test_teacher_build_preserves_host_and_only_active_local_rng(
    tmp_path, monkeypatch, fail, family, index
):
    import parascale.workloads

    student = torch.nn.Linear(2, 2)
    checkpoint = tmp_path / "teacher.pt"
    torch.save(student.state_dict(), checkpoint)
    events = []
    states = {"cuda": torch.tensor([11]), "npu": torch.tensor([22])}

    def forbidden(*args, **kwargs):
        raise AssertionError("must not probe unrelated or enumerate accelerator devices")

    def backend(name):
        def current():
            assert family == name
            events.append((name, "current"))
            return 3

        def get(index):
            assert family == name and index == 3
            events.append((name, "get", index))
            return states[name].clone()

        def put(state, index):
            assert family == name and index == 3
            events.append((name, "set", index))
            states[name] = state.clone()

        return SimpleNamespace(is_initialized=lambda: False,
                               current_device=current, get_rng_state=get,
                               set_rng_state=put, device_count=forbidden,
                               get_rng_state_all=forbidden, is_available=forbidden)

    for name in ("cuda", "npu"):
        module = backend(name)
        if name == "cuda":
            for attr, value in vars(module).items():
                monkeypatch.setattr(torch.cuda, attr, value)
        else:
            monkeypatch.setattr(torch, name, module, raising=False)

    def build(config):
        random.random()
        np.random.random()
        torch.rand(7)
        if family != "cpu":
            states[family].add_(1)
        if fail:
            raise RuntimeError("teacher failed")
        return torch.nn.Linear(2, 2), None, None, None

    monkeypatch.setattr(parascale.workloads, "build_training_components", build)
    cpu, host, numpy = torch.get_rng_state(), random.getstate(), np.random.get_state()
    spec = {"config": {}, "checkpoint": str(checkpoint)}
    device = SimpleNamespace(type=family, index=index)
    if fail:
        with pytest.raises(RuntimeError, match="teacher failed"):
            distillation._load_teacher(student, spec, device=device)
    else:
        teacher, _ = distillation._load_teacher(student, spec, device=device)
        for key, value in student.state_dict().items():
            assert torch.equal(value, teacher.state_dict()[key])
    assert torch.equal(cpu, torch.get_rng_state())
    assert host == random.getstate()
    actual = np.random.get_state()
    assert numpy[0] == actual[0] and np.array_equal(numpy[1], actual[1])
    assert numpy[2:] == actual[2:]
    assert states["cuda"].item() == 11 and states["npu"].item() == 22
    assert len(events) == (0 if family == "cpu" else 3 if index is None else 2)


def test_default_cpu_teacher_does_not_probe_accelerators(tmp_path, monkeypatch):
    import parascale.workloads

    student = torch.nn.Linear(2, 2)
    checkpoint = tmp_path / "teacher.pt"
    torch.save(student.state_dict(), checkpoint)

    def forbidden():
        raise AssertionError("CPU teacher must not probe accelerators")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=forbidden), raising=False)
    monkeypatch.setattr(parascale.workloads, "build_training_components",
                        lambda config: (torch.nn.Linear(2, 2), None, None, None))
    before = torch.get_rng_state()
    distillation._load_teacher(student, {"config": {}, "checkpoint": str(checkpoint)})
    assert torch.equal(before, torch.get_rng_state())


def test_objective_forwards_explicit_device_hint(monkeypatch):
    from parascale.distillation import DistillationConfig

    student, teacher = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    hint = SimpleNamespace(type="npu", index=3)
    seen = []

    def load(model, spec, *, device):
        seen.append(device)
        return teacher, {}

    monkeypatch.setattr(distillation, "_load_teacher", load)
    objective, _ = distillation.build_distillation_objective(
        student, DistillationConfig(enabled=True), {}, device=hint
    )
    assert seen == [hint] and objective.teacher is teacher


def test_unavailable_requested_backend_does_not_fall_back(monkeypatch):
    monkeypatch.delattr(torch, "npu", raising=False)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="unavailable.*npu"):
        with distillation._preserve_teacher_rng(SimpleNamespace(type="npu", index=3)):
            pytest.fail("unavailable device must not enter teacher construction")
    assert torch.equal(before, torch.get_rng_state())


def test_unsupported_teacher_rng_device_rejected():
    with pytest.raises(ValueError, match="CPU, CUDA or NPU"):
        with distillation._preserve_teacher_rng("meta"):
            pytest.fail("unsupported device must not enter teacher construction")


@pytest.mark.parametrize("settings,match", [
    ({"training_backend": "ascend_native"}, "native"),
    ({"training_backend": "native_ddp"}, "native"),
    ({"precision": "bf16"}, "fp32"),
    ({"precision": "fp16"}, "fp32"),
    ({"gradient_accumulation_steps": 2}, "accumulation"),
    ({"tensor_parallel_size": 2}, "single-process"),
    ({"quantization": {"enabled": True}}, "quantization"),
])
def test_unqualified_gates_stay_closed(settings, match):
    from parascale.config import ParaScaleConfig

    runtime = ParaScaleConfig.from_dict({"training_backend": "native", **settings})
    with pytest.raises(ValueError, match=match):
        distillation.validate_distillation_request(
            {"distillation": {"enabled": True}, "runtime": {"accelerator": "npu"}},
            runtime,
        )


def test_native_npu_request_keeps_native_checkpoint_identity(tmp_path):
    from parascale.config import ParaScaleConfig

    checkpoint = tmp_path / "teacher.pt"
    torch.save(torch.nn.Linear(2, 2).state_dict(), checkpoint)
    runtime = ParaScaleConfig(training_backend="native", precision="fp32")
    config, _ = distillation.validate_distillation_request({
        "runtime": {"accelerator": "npu"},
        "distillation": {"enabled": True, "teacher": {
            "config": {}, "checkpoint": str(checkpoint)}},
    }, runtime)
    assert config.enabled and runtime.training_backend == "native"

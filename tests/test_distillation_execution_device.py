# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""CPU-only regression for the pre-placement distillation device hint."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from parascale.runtime import train_runner  # noqa: E402
from parascale.runtime.backends import devices  # noqa: E402


@pytest.mark.parametrize("local_rank", [None, "", "3"])
def test_objective_receives_execution_device_before_student_placement(
    tmp_path, monkeypatch, local_rank
):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    if local_rank is not None:
        monkeypatch.setenv("LOCAL_RANK", local_rank)
    student = torch.nn.Linear(2, 2)
    execution_device = SimpleNamespace(type="npu", index=int(local_rank or 0))
    resolved = []

    def resolve(torch_module, *, local_rank=0, requested_device=None):
        assert torch_module is torch
        assert requested_device is None
        resolved.append(local_rank)
        return execution_device

    def unexpected_accelerator_init(*args, **kwargs):
        pytest.fail("resolving the hint must not initialize another accelerator")

    class ObjectiveReached(Exception):
        pass

    def build_objective(model, config, teacher_spec, **kwargs):
        assert next(model.parameters()).device.type == "cpu"
        assert kwargs.get("device") is execution_device
        assert resolved == [int(local_rank or 0)]
        raise ObjectiveReached

    monkeypatch.setattr(devices, "resolve_torch_device", resolve)
    monkeypatch.setattr(torch.cuda, "init", unexpected_accelerator_init)
    monkeypatch.setattr(torch.cuda, "set_device", unexpected_accelerator_init)
    monkeypatch.setattr(train_runner, "build_training_components",
                        lambda config: (student, None, [], None))
    monkeypatch.setattr(train_runner, "build_distillation_objective", build_objective)
    checkpoint = tmp_path / "teacher.pt"
    checkpoint.touch()
    config = {
        "parascale": {"training_backend": "native"},
        "training": {"checkpoint_dir": str(tmp_path / "student")},
        "distillation": {
            "enabled": True,
            "task": "classification",
            "teacher": {"config": {}, "checkpoint": str(checkpoint)},
        },
    }
    with pytest.raises(ObjectiveReached):
        train_runner.run_train_from_config(config)

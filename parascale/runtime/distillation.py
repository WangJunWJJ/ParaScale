# -*- coding: utf-8 -*-
# @Time : 2026/11/13 下午4:30
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Connect online distillation to existing workload builders and checkpoints."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

from parascale.config import ParaScaleConfig
from parascale.distillation import DetectionDistillationConfig, DistillationConfig
from parascale.runtime.lifecycle import is_distributed_launch


@contextmanager
def _preserve_teacher_rng(device):
    """Preserve host and one requested-device RNG, without accelerator probes.

    Snapshot the requested local device even before its first allocation: teacher
    builders may call manual_seed, which also changes lazy accelerator seeds.
    A missing index means the requested backend's current device. This
    single-process path does not preserve other devices' RNG streams.
    """
    import torch

    from parascale.runtime.training.random_state import (
        capture_rng_state,
        restore_rng_state,
    )

    device = torch.device(device) if isinstance(device, str) else device
    if device.type not in {"cpu", "cuda", "npu"}:
        raise ValueError("teacher RNG device must be CPU, CUDA or NPU")
    host = capture_rng_state()
    cpu = torch.get_rng_state()
    accelerator = None
    try:
        if device.type != "cpu":
            backend = getattr(torch, device.type, None)
            if backend is None:
                raise RuntimeError(f"Requested teacher RNG backend is unavailable: {device.type}")
            index = backend.current_device() if device.index is None else device.index
            accelerator = (backend, index, backend.get_rng_state(index))
        yield
    finally:
        restore_rng_state(host)
        torch.set_rng_state(cpu)
        if accelerator is not None:
            backend, index, state = accelerator
            backend.set_rng_state(state, index)


def validate_distillation_request(
    config_data: dict[str, Any],
    runtime: ParaScaleConfig,
) -> tuple[DistillationConfig | DetectionDistillationConfig, dict[str, Any]]:
    """Validate the CLI execution boundary before constructing any model.

    Returns the objective configuration and teacher source specification.
    Raises ValueError for unsupported execution combinations or missing sources.
    """
    section = config_data.get("distillation", {})
    if not isinstance(section, dict):
        raise ValueError("distillation must be a mapping")
    options = dict(section)
    teacher = options.pop("teacher", {})
    if options.get("task") == "detection":
        config = DetectionDistillationConfig.from_dict(options)
    else:
        config = DistillationConfig.from_dict(options)
    if not config.enabled:
        return config, {}
    if (
        config.task == "detection"
        and config_data.get("training", {}).get("workload") != "yolo_detection"
    ):
        raise ValueError("detection distillation requires workload=yolo_detection")
    if runtime.training_backend != "native" or is_distributed_launch():
        raise ValueError(
            "distillation currently requires a single-process native backend"
        )
    if any(
        getattr(runtime, field) != 1
        for field in (
            "data_parallel_size",
            "model_parallel_size",
            "tensor_parallel_size",
            "pipeline_parallel_size",
        )
    ):
        raise ValueError(
            "distillation currently requires single-process parallel sizes of one"
        )
    if runtime.precision != "fp32":
        raise ValueError("distillation currently requires precision=fp32")
    if runtime.adapter_only_checkpoint:
        raise ValueError("distillation requires full checkpoints")
    if runtime.quantization.enabled:
        raise ValueError("combined distillation and quantization is not yet validated")
    training = config_data.get("training", {})
    if (
        runtime.gradient_accumulation_steps != 1
        or training.get("gradient_accumulation_steps", 1) != 1
    ):
        raise ValueError("distillation gradient accumulation is not yet validated")
    if (
        not isinstance(teacher, dict)
        or set(teacher) != {"config", "checkpoint"}
        or not isinstance(teacher["config"], dict)
        or not isinstance(teacher["checkpoint"], str)
        or not teacher["checkpoint"]
    ):
        raise ValueError(
            "distillation.teacher requires config mapping and checkpoint path"
        )
    if not Path(teacher["checkpoint"]).is_file():
        raise ValueError("distillation teacher checkpoint does not exist")
    if (
        config.task == "detection"
        and teacher["config"].get("training", {}).get("workload") != "yolo_detection"
    ):
        raise ValueError("detection teacher requires workload=yolo_detection")
    return config, deepcopy(teacher)


def build_distillation_objective(
    student: Any,
    config: DistillationConfig,
    teacher_spec: dict[str, Any],
    *,
    device: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Load a frozen teacher and return a loss callable plus a resume contract.

    Accepts a tensor state dictionary or a native backend_state.pt checkpoint.
    Teacher state and optimizer are never embedded in student checkpoints.
    Invalid or incomplete teacher state raises ValueError or RuntimeError.

    device is an optional RNG-only hint for the student's intended execution
    device. Pre-placement callers must pass it explicitly; the default protects
    the student's existing parameter device, which may still be CPU. It does
    not place either model or change backend/precision capability gates.
    """
    from parascale.distillation import OnlineDistillationLoss

    teacher, metadata = (
        _load_teacher(student, teacher_spec)
        if device is None
        else _load_teacher(student, teacher_spec, device=device)
    )
    if config.task == "causal_lm":
        student_tokenizer = getattr(student, "tokenizer_identity", None)
        teacher_tokenizer = getattr(teacher, "tokenizer_identity", None)
        if (
            not isinstance(student_tokenizer, str)
            or not student_tokenizer
            or student_tokenizer != teacher_tokenizer
        ):
            raise ValueError(
                "causal distillation requires identical verified tokenizer identities"
            )
        metadata["tokenizer_identity"] = student_tokenizer
    objective = OnlineDistillationLoss(student, teacher, config)
    metadata.update(kind="online_logits_distillation", config=config.to_dict())
    return objective, metadata


def build_detection_distillation_components(student, config, teacher_spec, loss_fn):
    """Prepare trainable projections before constructing the student optimizer."""
    from parascale.distillation.detection import create_detection_distillation

    teacher, metadata = _load_teacher(student, teacher_spec)
    model, objective = create_detection_distillation(student, teacher, config, loss_fn)
    metadata.update(kind="yolo_feature_distillation", config=config.to_dict())
    return model, objective, metadata


def _load_teacher(student, teacher_spec, *, device=None):
    import torch

    from parascale.workloads import build_training_components

    source = Path(teacher_spec["checkpoint"])
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "backend_state" in state:
        backend = state["backend_state"]
        state = backend.get("model_state_dict") if isinstance(backend, dict) else None
    if (
        not isinstance(state, dict)
        or not state
        or not all(isinstance(item, torch.Tensor) for item in state.values())
    ):
        raise ValueError(
            "teacher checkpoint must contain a full tensor model_state_dict"
        )
    teacher_config = teacher_spec["config"]
    config_digest = hashlib.sha256(
        json.dumps(
            teacher_config,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    # Teacher initialization must not alter the student's dropout/RNG trajectory.
    if device is None:
        parameter = next(student.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
    with _preserve_teacher_rng(device):
        teacher, teacher_optimizer, teacher_data, _ = build_training_components(
            teacher_config
        )
    del teacher_optimizer, teacher_data
    if teacher_config.get("training", {}).get(
        "workload"
    ) == "yolo_detection" and not any(
        key.startswith("wrapped_model.") for key in state
    ):
        teacher.wrapped_model.load_state_dict(state, strict=True)
    else:
        teacher.load_state_dict(state, strict=True)
    for model in (student, teacher):
        if any(
            p.is_floating_point() and p.dtype != torch.float32
            for p in model.parameters()
        ):
            raise ValueError("native distillation models must have fp32 parameters")
    metadata = {
        "schema_version": 1,
        "teacher_checkpoint_sha256": digest.hexdigest(),
        "teacher_config_sha256": config_digest,
    }
    return teacher, metadata

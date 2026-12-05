# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午9:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Explicit runtime qualification independent of model partitioning."""

from contextlib import contextmanager
from typing import Any


def stage_platform(kind: str) -> Any:
    """Select one built-in policy without importing accelerator extensions."""
    if kind == "cuda":
        from .platform_adapters import cuda

        return cuda
    if kind == "npu":
        from .platform_adapters import npu

        return npu
    if kind == "cpu":
        from .platform_adapters import cpu

        return cpu
    raise ValueError(f"Unsupported stage accelerator: {kind}")


def collective_metric_dtype(device: Any) -> Any:
    """Preserve the qualified metric dtype for the selected collective backend."""
    import torch

    return getattr(torch, stage_platform(device.type).metric_dtype)


def synchronize(device: Any) -> None:
    """Wait for the selected device only; CPU test execution needs no wait."""
    import torch

    stage_platform(device.type).synchronize(torch, device)


def validate_stage_platform(
    torch: Any, device: Any, backend: str, config: Any, precision: str
) -> None:
    """Reject unqualified platforms before mesh creation or model mutation."""
    adapter = stage_platform(device.type)
    adapter.validate(torch, config, precision)
    if backend != adapter.backend:
        raise ValueError(f"{device.type.upper()} stages require {adapter.backend.upper()}")


def require_stage_operation(device: Any, operation: str) -> None:
    """Reject accelerator operations that do not yet have a qualified adapter."""
    stage_platform(device.type).require_operation(operation)


def checkpoint_rng_key(device: Any) -> str:
    """Keep device RNG payloads distinct so cross-accelerator loads fail closed."""
    return stage_platform(device.type).rng_key


def _dtensor_random(device: Any) -> Any:
    if device.type not in ("cuda", "npu"):
        return None
    import torch.distributed.tensor._random as random

    return random


def _check_dtensor_tracker(random: Any, device: Any) -> None:
    tracker = random._rng_tracker
    if tracker is not None and (
        type(tracker) is not random.OffsetBasedRNGTracker
        or tracker._device != device
        or type(tracker.distribute_region_enabled) is not bool
    ):
        raise ValueError("Unsupported DTensor RNG tracker or device")


def capture_dtensor_rng(device: Any) -> Any:
    """Capture only pinned native tracker state; never initialize a tracker."""
    import torch

    random = _dtensor_random(device)
    if random is None or random._rng_tracker is None:
        return None
    _check_dtensor_tracker(random, device)
    tracker = random._rng_tracker
    version = torch.__version__.split("+")[0]
    saved = dict(
        torch_version=version,
        device=str(device),
        enabled=tracker.distribute_region_enabled,
    )
    if version == "2.7.1":
        if set(tracker.rng_states) != {"parallel-rng"}:
            raise ValueError("Unsupported DTensor RNG state keys")
        saved["state"] = tracker.rng_states["parallel-rng"].clone()
    validate_dtensor_rng(saved, device)
    return saved


def validate_dtensor_rng(saved: Any, device: Any) -> None:
    """Validate without modifying live/default RNG or constructing a tracker."""
    import torch

    random = _dtensor_random(device)
    if random is not None:
        _check_dtensor_tracker(random, device)
    if saved is None:
        return
    version = torch.__version__.split("+")[0]
    keys = {"torch_version", "device", "enabled"}
    if version == "2.7.1":
        keys.add("state")
    if (
        random is None
        or version not in ("2.7.1", "2.9.1")
        or type(saved) is not dict
        or set(saved) != keys
        or saved["torch_version"] != version
        or saved["device"] != str(device)
        or type(saved["enabled"]) is not bool
    ):
        raise ValueError("DTensor RNG snapshot schema/version/device mismatch")
    if version == "2.7.1":
        state = saved["state"]
        # Both pinned native seed/offset accessors require a 16-byte CPU tensor.
        if (
            type(state) is not torch.Tensor
            or state.device.type != "cpu"
            or state.dtype != torch.uint8
            or tuple(state.shape) != (16,)
            or not state.is_contiguous()
        ):
            raise ValueError("Invalid DTensor RNG state tensor")
        torch.Generator(device=device).set_state(state.clone())


def restore_dtensor_rng(saved: Any, device: Any, *, mesh: Any) -> None:
    """Apply after coordinated validation, with no RNG synchronization collective."""
    validate_dtensor_rng(saved, device)
    random = _dtensor_random(device)
    if random is None:
        return
    if saved is None:
        random._rng_tracker = None
        return
    tracker = random._rng_tracker
    if tracker is None:
        if mesh is None:
            raise ValueError("Restoring DTensor RNG requires the trainer device mesh")
        tracker = random.OffsetBasedRNGTracker(mesh, run_state_sync=False)
    tracker.distribute_region_enabled = saved["enabled"]
    if saved["torch_version"] == "2.7.1":
        tracker.rng_states.clear()
        tracker.rng_states["parallel-rng"] = saved["state"].clone()
    random._rng_tracker = tracker


@contextmanager
def stage_rng_context(device: Any) -> Any:
    """Preserve default RNG and exact native DTensor tracker across evaluation."""
    import torch

    random = _dtensor_random(device)
    original = random._rng_tracker if random is not None else None
    saved = capture_dtensor_rng(device)
    accelerator = device.type in ("cuda", "npu")
    with torch.random.fork_rng(
        devices=[device.index] if accelerator else [],
        device_type=device.type if accelerator else "cuda",
    ):
        try:
            yield
        finally:
            if random is not None:
                random._rng_tracker = original
                if original is not None:
                    original.distribute_region_enabled = saved["enabled"]
                    if saved["torch_version"] == "2.7.1":
                        original.rng_states.clear()
                        original.rng_states["parallel-rng"] = saved["state"].clone()


def parallelize_stage_module(module: Any, mesh: Any, plan: dict[str, Any]) -> None:
    """Apply validated exact paths once, avoiding Torch 2.7 nested-path traversal."""
    from torch.distributed.tensor.parallel import parallelize_module

    for name, style in plan.items():
        parallelize_module(module.get_submodule(name), mesh, style)

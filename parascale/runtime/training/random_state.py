# -*- coding: utf-8 -*-
# @Time : 2026/11/13 下午5:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Weights-only-safe process RNG snapshots, including optional accelerators."""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from typing import Any


def capture_rng_state(torch: Any = None) -> dict[str, Any]:
    state = {"python": random.getstate()}
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        algorithm, keys, position, has_gauss, cached = np.random.get_state()
        state["numpy"] = (
            algorithm,
            keys.tolist(),
            int(position),
            int(has_gauss),
            float(cached),
        )
    if torch is not None:
        state["torch_cpu"] = torch.get_rng_state()
        for name in ("cuda", "npu"):
            device = getattr(torch, name, None)
            if device is not None and device.is_available():
                state[f"torch_{name}"] = device.get_rng_state_all()
    return state


def validate_rng_state(state: Any, torch: Any) -> None:
    """Preflight version-1 runtime RNG without changing process generators.

    NPU validation is structural only; opaque state bytes are not semantically
    validated because no private NPU generator API is assumed.
    """
    try:
        if not isinstance(state, dict) or not {"python", "torch_cpu"} <= state.keys():
            raise ValueError("missing Python or Torch CPU state")
        if state.keys() - {"python", "numpy", "torch_cpu", "torch_cuda", "torch_npu"}:
            raise ValueError("unsupported RNG stream")
        python = state["python"]
        if not isinstance(python, tuple) or len(python) != 3:
            raise ValueError("invalid Python state")
        if python[2] is not None and (
            type(python[2]) is not float or not math.isfinite(python[2])
        ):
            raise ValueError("invalid Python Gaussian cache")
        random.Random().setstate(python)
        if "numpy" in state:
            import numpy as np

            algorithm, keys, position, has_gauss, cached = state["numpy"]
            if (
                algorithm != "MT19937"
                or not isinstance(keys, list)
                or len(keys) != 624
                or any(type(key) is not int or not 0 <= key < 2**32 for key in keys)
                or type(position) is not int or not 0 <= position <= 624
                or type(has_gauss) is not int or has_gauss not in (0, 1)
                or type(cached) is not float or not math.isfinite(cached)
            ):
                raise ValueError("invalid NumPy state")
            np.random.RandomState().set_state(
                (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)
            )
        torch.Generator(device="cpu").set_state(state["torch_cpu"])
        for name in ("cuda", "npu"):
            key = f"torch_{name}"
            if key not in state:
                continue
            device = getattr(torch, name, None)
            if device is None or not device.is_available():
                raise ValueError(f"requires unavailable {name}")
            if not callable(getattr(device, "set_rng_state_all", None)):
                raise ValueError(f"cannot restore {name} state")
            saved = state[key]
            current = device.get_rng_state_all()
            if not isinstance(saved, (list, tuple)) or not saved or len(saved) != len(current):
                raise ValueError(f"invalid {name} device count")
            for index, (value, expected) in enumerate(zip(saved, current)):
                if (
                    not torch.is_tensor(value)
                    or value.dtype != torch.uint8
                    or value.device.type != "cpu"
                    or value.ndim != 1
                    or value.numel() != expected.numel()
                ):
                    raise ValueError(f"invalid {name} byte state")
                if name == "cuda":
                    torch.Generator(device=f"cuda:{index}").set_state(value)
                # NPU exposes get/set_rng_state_all; do not assume a private generator API.
    except Exception as exc:
        raise ValueError(f"Invalid checkpoint RNG state: {exc}") from exc


def restore_rng_state(state: dict[str, Any], torch: Any = None) -> None:
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        import numpy as np

        algorithm, keys, position, has_gauss, cached = state["numpy"]
        np.random.set_state(
            (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)
        )
    if torch is not None:
        if state.get("torch_cpu") is not None:
            torch.set_rng_state(state["torch_cpu"])
        for name in ("cuda", "npu"):
            if state.get(f"torch_{name}") is not None:
                device = getattr(torch, name, None)
                if device is None or not device.is_available():
                    raise RuntimeError(
                        f"Checkpoint requires unavailable {name} RNG state"
                    )
                device.set_rng_state_all(state[f"torch_{name}"])


@contextmanager
def preserve_rng_state():
    """Keep iterator setup/replay from advancing restored model RNG streams."""
    try:
        import torch
    except ImportError:
        torch = None
    state = capture_rng_state(torch)
    try:
        yield
    finally:
        restore_rng_state(state, torch)

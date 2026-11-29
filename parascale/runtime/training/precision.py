# -*- coding: utf-8 -*-
# @Time : 2026/6/22 下午7:51
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Mixed precision controller for the training runtime."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Any

from parascale.runtime.backends.devices import current_accelerator

_NATIVE_AMP_BACKENDS = {"native", "native_ddp", "ascend_native"}


class PrecisionController:
    """Own AMP scaler, autocast, backward, and optimizer-step branching."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.optimizer_updated = False
        self._pending_scaler_state = None

    def setup_scaler(self) -> None:
        precision = str(getattr(self.engine.config, "precision", "fp32"))
        if precision != "fp16" or self.backend_name() not in _NATIVE_AMP_BACKENDS:
            if self._pending_scaler_state is not None:
                raise ValueError("checkpoint AMP scaler requires native FP16 training")
            self.engine.amp_scaler = None
            return
        if self.engine.amp_scaler is not None:
            self._restore_pending_scaler()
            return
        try:
            import torch

            accelerator = current_accelerator(torch)
            if accelerator == "cuda":
                self.engine.amp_scaler = torch.cuda.amp.GradScaler()
            elif accelerator == "npu":
                try:
                    scaler = torch.npu.amp.GradScaler()
                    if not scaler.is_enabled():
                        raise RuntimeError("GradScaler is disabled")
                except Exception as exc:
                    raise RuntimeError("NPU FP16 AMP scaler is unavailable") from exc
                self.engine.amp_scaler = scaler
            else:
                self.engine.amp_scaler = None
        except ImportError:
            self.engine.amp_scaler = None
        self._restore_pending_scaler()

    def _restore_pending_scaler(self) -> None:
        if self._pending_scaler_state is not None:
            if self.engine.amp_scaler is None:
                raise RuntimeError("cannot restore AMP scaler without a supported accelerator")
            self.engine.amp_scaler.load_state_dict(self._pending_scaler_state)
            self._pending_scaler_state = None

    def state_dict(self) -> dict[str, Any]:
        """Return the scaler state needed for numerically equivalent resume."""
        scaler = getattr(self.engine, "amp_scaler", None)
        return {"amp_scaler": scaler.state_dict() if scaler is not None else self._pending_scaler_state}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore lazily, since backend/scaler setup follows checkpoint loading."""
        self._pending_scaler_state = state.get("amp_scaler")

    def autocast_context(self):
        precision = str(getattr(self.engine.config, "precision", "fp32"))
        if precision not in {"bf16", "fp16"} or self.backend_name() not in _NATIVE_AMP_BACKENDS:
            return nullcontext()
        try:
            import torch

        except ImportError:
            return nullcontext()
        accelerator = current_accelerator(torch)
        if accelerator == "cpu":
            return nullcontext()
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        if accelerator == "npu":
            return self._npu_autocast_context(torch, dtype)
        return torch.autocast(device_type=accelerator, dtype=dtype)

    @staticmethod
    @contextmanager
    def _npu_autocast_context(torch: Any, dtype: Any):
        try:
            context = torch.autocast(device_type="npu", dtype=dtype)
        except Exception as exc:
            raise RuntimeError("NPU autocast is unavailable for the requested dtype") from exc
        with context:
            # Some AMP implementations warn and disable unsupported precision.
            if not torch.is_autocast_enabled("npu"):
                raise RuntimeError("NPU autocast did not enable the requested precision")
            yield

    def backward(self, loss: Any) -> bool:
        scaler = getattr(self.engine, "amp_scaler", None)
        if scaler is not None and self.backend_name() in _NATIVE_AMP_BACKENDS:
            scaler.scale(loss).backward()
            return True
        return False

    def step(self, optimizer: Any = None) -> bool:
        scaler = getattr(self.engine, "amp_scaler", None)
        if scaler is not None and self.backend_name() in _NATIVE_AMP_BACKENDS:
            self.optimizer_updated = False
            if optimizer is None:
                optimizer = getattr(self.engine.training_backend, "optimizer", None)
            if optimizer is not None:
                clip_norm = getattr(self.engine.config, "grad_clip_norm", None)
                if clip_norm is not None:
                    scaler.unscale_(optimizer)
                    self.engine.training_backend.clip_gradients(float(clip_norm), optimizer)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                self.optimizer_updated = scaler.get_scale() >= scale_before
                if hasattr(optimizer, "zero_grad"):
                    optimizer.zero_grad()
            return True
        return False

    def backend_name(self) -> str:
        backend_name = getattr(self.engine, "_backend_name", None)
        if callable(backend_name):
            return str(backend_name())
        return str(getattr(self.engine.config, "training_backend", "native"))


__all__ = ["PrecisionController"]

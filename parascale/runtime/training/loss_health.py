# -*- coding: utf-8 -*-
# @Time : 2026/12/2 下午2:21
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Hardware-neutral health check at the normalized, pre-AMP backward boundary."""

import math
import sys
from numbers import Real
from typing import Any


def require_active_loss_health(engine: Any) -> None:
    """Reject reuse after invalid loss; partial accumulated gradients may remain.

    The caller must discard those gradients and construct a new engine. Direct
    optimizer calls outside the runtime remain the caller's responsibility.
    Raises RuntimeError before fit/backward/step/checkpoint on an aborted engine.
    """
    if getattr(engine, "_loss_health_failed", False):
        raise RuntimeError(
            "training engine aborted after nonfinite loss; discard partial gradients "
            "and use a new engine before restarting training"
        )


def require_finite_loss(loss: Any, backend_name: str, *, zero_stage: int = 0) -> None:
    """Reject nonfinite backward losses before scaling or gradient computation.

    Args:
        loss: Actual normalized backward tensor, numeric scalar, or opaque mock.
        backend_name: Runtime backend name; distributed backends use WORLD.
        zero_stage: Existing optimizer policy; native ZeRO1 also needs consensus.
    Returns:
        None. Opaque no-torch test doubles retain their existing behavior.
    Raises:
        FloatingPointError: This rank or a participating rank has invalid loss.

    Matches global_normalization's default-group semantics for native_ddp,
    fsdp and deepspeed, and covers native ZeRO1 optimizer collectives without
    changing normalization. Arbitrary subgroups are unsupported. All ranks must reach this
    boundary in the same order; forward exceptions/unjoined ranks are outside
    this guard. One scalar device reduction precedes any rank-local decision.
    This is not a gradient check and deliberately precedes AMP scaling.
    """
    # Tensor creation already imports torch; do not introduce it into mock runs.
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(loss, getattr(torch, "Tensor", ())):
        finite = torch.isfinite(loss.detach()).all().to(dtype=torch.int32)
        if backend_name in {"native_ddp", "fsdp", "deepspeed"} or (
            backend_name == "native" and zero_stage == 1
        ):
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        healthy = bool(finite.item())
    elif isinstance(loss, Real):
        healthy = math.isfinite(loss)
    else:
        return
    if not healthy:
        raise FloatingPointError("nonfinite backward loss on this or a participating rank")

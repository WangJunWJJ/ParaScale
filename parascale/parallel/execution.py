# -*- coding: utf-8 -*-
# @Time : 2026/11/21 下午6:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Explicit CUDA/NPU stage execution using PyTorch's distributed primitives.

This does not enable TP/PP for the ordinary workload CLI. The caller supplies
one local stage, its input example, a TP plan and an initialized process group.
NPU execution admits selected FP32 layouts on torch 2.7.1 with
torch_npu 2.7.1.post4 and HCCL; NPU checkpoints use the rank format.
"""

from __future__ import annotations

import inspect
import json
import math
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from .distributed import DistributedParallelConfig
from .loss import SummedLoss
from .platform import (
    collective_metric_dtype,
    parallelize_stage_module,
    stage_rng_context,
    validate_stage_platform,
)
from .precision import autocast_context, validate_precision


def _validate_example_input(example: Any, stage: int, precision: str = "fp32") -> None:
    import torch

    if (
        not isinstance(example, torch.Tensor)
        or example.ndim < 1
        or example.shape[0] < 1
    ):
        raise ValueError("example input must contain one nonempty microbatch")
    if (
        example.dtype != torch.float32
        and not (stage == 0 and example.dtype == torch.int64)
        and not (stage > 0 and precision == "bf16" and example.dtype == torch.bfloat16)
    ):
        raise ValueError(
            "stage input must be float32, int64 on the first stage, "
            "or bfloat16 on later stages with bf16 precision"
        )


def _validate_constructor(
    module, config, example, loss_fn, summed_loss, tensor_plan, precision
):
    """Check local arguments without creating subgroups or mutating the module."""
    import torch
    import torch.distributed as dist

    validate_stage_platform(
        torch, example.device, dist.get_backend(), config, precision
    )
    config.validate_world_size(dist.get_world_size())
    _validate_example_input(example, config.coordinates(dist.get_rank())[1], precision)
    validate_precision(precision, example.device)
    if int(os.environ.get("LOCAL_WORLD_SIZE", config.world_size)) != config.world_size:
        raise ValueError("Only single-node execution has been validated")
    if (loss_fn is None) == (summed_loss is None):
        raise ValueError("Provide exactly one of loss_fn or summed_loss")
    if loss_fn is not None and not callable(loss_fn):
        raise ValueError("loss_fn must be callable")
    if summed_loss is not None and (
        not callable(summed_loss)
        or not callable(getattr(summed_loss, "normalization_count", None))
    ):
        raise ValueError("summed_loss requires a callable normalization_count")
    if any(
        p.device != example.device or p.dtype != torch.float32
        for p in module.parameters()
    ):
        raise ValueError("Stage parameters must be float32 on the input device")
    if any(buffer.device != example.device for buffer in module.buffers()):
        raise ValueError("Stage buffers must be on the input device")
    if config.tp_size > 1 and not tensor_plan:
        raise ValueError("TP requires an explicit model-specific tensor_plan")
    if config.tp_size == 1 and tensor_plan:
        raise ValueError("tensor_plan requires tp_size > 1")
    if tensor_plan:
        missing = set(tensor_plan) - set(dict(module.named_modules()))
        if missing:
            raise ValueError(f"Unknown tensor_plan modules: {sorted(missing)}")
    if config.pp_size > 1 and summed_loss is not None:
        from .pipeline_stage import pipeline_schedule_type

        schedule_type = pipeline_schedule_type(config.pipeline_schedule)
        if "scale_grads" not in inspect.signature(schedule_type).parameters:
            raise RuntimeError(
                "Summed loss requires explicit schedule scale_grads=False"
            )


def _registered_python_ddp_hooks(wrapper: Any) -> list:
    """Read Torch 2.9.1's Python hook registry, not C++ reducer mutations."""
    hooks = getattr(wrapper, "_comm_hooks", None)
    if type(hooks) is not list or any(
        type(entry) is not tuple or len(entry) != 2 or not callable(entry[0])
        for entry in hooks
    ):
        raise ValueError("Missing or malformed DDP Python hook registry")
    return hooks


@dataclass
class ParallelStepResult:
    """DP-averaged loss and opt-in output (only on the last pipeline stage)."""

    loss: float
    output: Any = None
    normalization_count: int | None = None


class DistributedTrainer:
    """Fixed-shape stage training with FP32 parameters on admitted CUDA/NPU layouts.

    CUDA uses NCCL with torch 2.9.1. NPU uses HCCL with torch 2.7.1 and
    torch_npu 2.7.1.post4, supports FP32 training/evaluation and rank checkpoints.

    loss_fn is a scalar mean over equal-sized samples/tokens. Alternatively,
    summed_loss explicitly supplies a scalar sum and valid-unit count, including
    ignored labels and locally empty targets. Each TP/PP group receives the same local
    data; different DP replicas receive different samples. Caller owns optimizer
    steps, data sampling, process-group lifetime and job-level error handling.
    """

    def __init__(
        self,
        module: Any,
        config: DistributedParallelConfig,
        example_input: Any,
        loss_fn: Any = None,
        *,
        tensor_plan: dict[str, Any] | None = None,
        summed_loss: SummedLoss | None = None,
        checkpoint_context: dict[str, Any] | None = None,
        precision: str = "fp32",
        ddp_comm_hook: str = "none",
    ) -> None:
        import torch
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh

        if not dist.is_initialized():
            raise RuntimeError("Initialize a CUDA/NCCL or NPU/HCCL process group first")
        error, signature = None, None
        hook = None
        try:
            _validate_constructor(
                module,
                config,
                example_input,
                loss_fn,
                summed_loss,
                tensor_plan,
                precision,
            )
            if type(ddp_comm_hook) is not str or ddp_comm_hook not in (
                "none",
                "bf16_compress",
            ):
                raise ValueError("ddp_comm_hook must be none or bf16_compress")
            if ddp_comm_hook == "bf16_compress":
                if (
                    config.dp_size not in (2, 4)
                    or config.tp_size != 1
                    or config.pp_size != 1
                ):
                    raise ValueError("bf16_compress requires pure DP2 or DP4")
                validate_precision("bf16", example_input.device)
                if torch.cuda.nccl.version() <= (2, 9, 6):
                    raise ValueError("bf16_compress requires NCCL newer than 2.9.6")
                from parascale.communication.hooks import get_ddp_comm_hook

                hook = get_ddp_comm_hook(ddp_comm_hook)
                if not callable(hook):
                    raise ValueError("bf16_compress DDP hook is unavailable")
            validate_example = getattr(module, "validate_example_inputs", None)
            if validate_example is not None:
                validate_example(example_input)
            from .checkpoint_context import canonical_checkpoint_context

            context = (
                canonical_checkpoint_context(checkpoint_context)
                if checkpoint_context is not None
                else None
            )
            if (
                checkpoint_context is not None
                and checkpoint_context["precision"] != precision
            ):
                raise ValueError(
                    "Checkpoint context precision must match execution precision"
                )
            if context is not None:
                detached = json.loads(context)
                execution = detached.setdefault("execution", {})
                if not isinstance(execution, dict):
                    raise ValueError("Checkpoint context execution must be an object")
                if (
                    execution.setdefault("ddp_comm_hook", ddp_comm_hook)
                    != ddp_comm_hook
                ):
                    raise ValueError(
                        "Checkpoint context ddp_comm_hook must match execution policy"
                    )
                context = canonical_checkpoint_context(detached)
            signature = (
                config.dp_size,
                config.tp_size,
                config.pp_size,
                config.microbatches,
                config.pipeline_schedule,
                summed_loss is not None,
                context,
                precision,
                ddp_comm_hook,
            )
        except Exception as exc:
            error = str(exc)
        records = [(error, signature)]
        if dist.get_world_size() > 1:
            records = [None] * dist.get_world_size()
            dist.all_gather_object(records, (error, signature))
        errors = [
            f"rank {rank}: {item[0]}" for rank, item in enumerate(records) if item[0]
        ]
        if errors:
            raise ValueError(
                f"Parallel constructor preflight failed: {'; '.join(errors)}"
            )
        if any(item[1] != records[0][1] for item in records):
            raise ValueError(
                "Parallel constructor preflight failed: topology, microbatches, schedule, loss mode, checkpoint context, precision and ddp_comm_hook must agree"
            )
        self._checkpoint_context = context
        self._precision = precision
        self._config = config
        self.device = example_input.device
        self.rank = dist.get_rank()
        self.dp_rank, self.pp_rank, self.tp_rank = config.coordinates(self.rank)
        # FSDP2 joins DP and TP submeshes; singleton PP must not split them.
        dimensions = [
            (name, size)
            for name, size in (
                ("dp", config.dp_size),
                ("pp", config.pp_size),
                ("tp", config.tp_size),
            )
            if size > 1
        ] or [("dp", 1)]
        self.mesh = init_device_mesh(
            self.device.type,
            tuple(size for _, size in dimensions),
            mesh_dim_names=tuple(name for name, _ in dimensions),
        )
        self.input_shape = tuple(example_input.shape)
        self.input_dtype = example_input.dtype
        self.loss_fn = loss_fn
        self.summed_loss = summed_loss
        self._normalization_count = None
        self._loss_scale = None
        self.module = module
        # TP only synchronizes planned layers and FSDP2 shards local state.
        # Establish one complete initial stage per DP/TP replica first.
        with torch.no_grad():
            for axis, size in (("tp", config.tp_size), ("dp", config.dp_size)):
                if size > 1:
                    group = self.mesh[axis].get_group()
                    source = dist.get_global_rank(group, 0)
                    for tensor in list(module.parameters()) + list(module.buffers()):
                        dist.broadcast(tensor, src=source, group=group)
        if config.tp_size > 1:
            parallelize_stage_module(module, self.mesh["tp"], tensor_plan)
        self.execution_module = module
        ddp_group = None
        if config.dp_size > 1:
            if config.tp_size > 1:
                from torch.distributed.fsdp import fully_shard

                fully_shard(module, mesh=self.mesh["dp"])
            else:
                from torch.nn.parallel import DistributedDataParallel

                ddp_group = self.mesh["dp"].get_group()
                self.execution_module = DistributedDataParallel(
                    module,
                    device_ids=[self.device.index],
                    process_group=ddp_group,
                )
        self._ddp_comm_hook = ddp_comm_hook
        self._execution_binding = (module, self.execution_module, ddp_group, hook)
        if hook is not None:
            from parascale.core.distributed.coordination import coordinated_call

            def register_hook():
                group = self.execution_module.process_group
                if group is None or group is not ddp_group:
                    raise ValueError(
                        "DDP wrapper must use the explicit DP process group"
                    )
                self.execution_module.register_comm_hook(state=group, hook=hook)
                self.validate_execution_policy()

            coordinated_call(register_hook, phase="DDP hook registration")
        self.schedule = None
        if config.pp_size > 1:
            from .pipeline_stage import (
                PrecisionPipelineStage,
                pipeline_schedule_type,
                validate_pipeline_contract,
            )

            stage = PrecisionPipelineStage(
                self.execution_module,
                self.pp_rank,
                config.pp_size,
                self.device,
                example_input,
                group=self.mesh["pp"].get_group(),
                precision=self.precision,
            )
            validate_pipeline_contract(stage, config)
            schedule_type = pipeline_schedule_type(config.pipeline_schedule)
            kwargs = {}
            if "scale_grads" in inspect.signature(schedule_type).parameters:
                kwargs["scale_grads"] = False
            self.schedule = schedule_type(
                stage, config.microbatches, loss_fn=self._microbatch_loss, **kwargs
            )

    @property
    def config(self) -> DistributedParallelConfig:
        """Return the frozen topology and schedule used to construct this executor."""
        return self._config

    @property
    def precision(self) -> str:
        """Return the fixed forward/loss policy; master parameters remain FP32."""
        return self._precision

    @property
    def checkpoint_context(self) -> dict[str, Any] | None:
        """Return a detached view of the constructor's immutable declaration."""
        return (
            json.loads(self._checkpoint_context)
            if self._checkpoint_context is not None
            else None
        )

    @property
    def ddp_comm_hook(self) -> str:
        """Return the effective gradient communication policy fixed at setup."""
        return self._ddp_comm_hook

    def validate_execution_policy(self) -> None:
        """Reject execution or communication drift before checkpoint IO."""
        module, wrapper, group, hook = self._execution_binding
        if self.module is not module:
            raise ValueError("Execution module changed after setup")
        if self.execution_module is not wrapper:
            raise ValueError("Execution wrapper changed after setup")
        if self.ddp_comm_hook != ("none" if hook is None else "bf16_compress"):
            raise ValueError("DDP communication policy changed after setup")
        context = self.checkpoint_context
        if context is not None:
            execution = context.get("execution")
            if (
                not isinstance(execution, dict)
                or execution.get("ddp_comm_hook") != self.ddp_comm_hook
            ):
                raise ValueError(
                    "Checkpoint context does not match the active DDP policy"
                )
        if group is not None:
            if wrapper.module is not module:
                raise ValueError("DDP wrapped module changed after setup")
            if wrapper.process_group is not group:
                raise ValueError("DDP process group changed after setup")
            hooks = _registered_python_ddp_hooks(wrapper)
            if hook is None:
                if hooks:
                    raise ValueError("Unexpected DDP communication hook")
            elif len(hooks) != 1 or hooks[0][0] is not hook or hooks[0][1] is not group:
                raise ValueError("DDP communication hook or state changed after setup")

    def parameters(self):
        """Return only this rank's local stage parameters for optimizer creation."""
        return self.module.parameters()

    def named_parameters(self):
        """Preserve caller stage names without DDP's module prefix."""
        return self.module.named_parameters()

    def _microbatch_loss(self, output: Any, target: Any) -> Any:
        with autocast_context(self.precision, self.device):
            if self.summed_loss is not None:
                loss = self.summed_loss(output, target)
                if loss.ndim != 0:
                    raise ValueError("summed_loss must return a scalar sum")
                return loss * self._loss_scale
            loss = self.loss_fn(output, target)
            if loss.ndim != 0:
                raise ValueError("loss_fn must return a scalar mean loss")
            return loss / self.config.microbatches

    def forward_backward(
        self, inputs: Any, targets: Any, *, return_outputs: bool = False
    ) -> ParallelStepResult:
        """Accumulate gradients for one local batch; caller zeroes and steps them.

        All ranks must call this with identical shapes within their TP/PP group.
        Last-stage targets must match the loss output contract. No optimizer or
        data-loader work is hidden inside this operation.
        Outputs are opt-in: ordinary training does not return/concatenate logits;
        native pipeline communication and backward caches remain schedule-owned.
        """
        with autocast_context("fp32", self.device):
            self._prepare_step(inputs, targets)
            return self._execute_step(inputs, targets, return_outputs=return_outputs)

    def _execute_step(
        self, inputs: Any, targets: Any, *, return_outputs: bool, backward: bool = True
    ) -> ParallelStepResult:
        """Execute with backward outside autocast, including under caller AMP."""
        import torch
        import torch.distributed as dist

        losses = []
        output = None
        if self.schedule is None:
            outputs = []
            for index, (batch, target) in enumerate(
                zip(
                    inputs.chunk(self.config.microbatches),
                    targets.chunk(self.config.microbatches),
                )
            ):
                # DDP must suppress synchronization during forward as well as backward.
                accumulate = (
                    self.config.dp_size > 1
                    and self.config.tp_size == 1
                    and (not backward or index < self.config.microbatches - 1)
                )
                context = (
                    self.execution_module.no_sync() if accumulate else nullcontext()
                )
                with context:
                    with autocast_context(self.precision, self.device):
                        prediction = self.execution_module(batch)
                        loss = self._microbatch_loss(prediction, target)
                    if not return_outputs:
                        # Autograd owns required tensors; avoid retaining extra logits.
                        del prediction
                    if backward:
                        loss.backward()
                losses.append(loss.detach())
                if return_outputs:
                    outputs.append(prediction.detach())
                    del prediction
                del loss
            output = torch.cat(outputs) if return_outputs else None
        else:
            step = self.schedule.step if backward else self.schedule.eval
            if self.pp_rank == 0:
                step(inputs, return_outputs=return_outputs)
            elif self.pp_rank == self.config.pp_size - 1:
                output = step(
                    target=targets, losses=losses, return_outputs=return_outputs
                )
            else:
                step(return_outputs=return_outputs)
        value = torch.zeros(
            (),
            device=self.device,
            dtype=torch.float32
            if backward
            else collective_metric_dtype(self.device),
        )
        if losses:
            stacked = torch.stack([loss.detach() for loss in losses])
            value.copy_(stacked.to(value.dtype).sum())
        if self.config.pp_size > 1:
            source = (
                self.dp_rank * self.config.pp_size + self.config.pp_size - 1
            ) * self.config.tp_size + self.tp_rank
            dist.broadcast(value, src=source, group=self.mesh["pp"].get_group())
        if self.config.dp_size > 1:
            dist.all_reduce(value, group=self.mesh["dp"].get_group())
            value.div_(self.config.dp_size)
        reported_loss = value.item()
        if not math.isfinite(reported_loss):
            raise FloatingPointError("Nonfinite distributed loss")
        return ParallelStepResult(
            reported_loss,
            output.detach() if return_outputs and output is not None else None,
            self._normalization_count,
        )

    def evaluate(
        self, inputs: Any, targets: Any, *, return_outputs: bool = False
    ) -> ParallelStepResult:
        """Evaluate one fixed-shape window on every rank without backward.

        Uses the same DP-only normalization and explicit precision as training.
        Preserves parameter gradients, module training flags, loss bookkeeping,
        CPU/current-device Torch RNG and DDP forward-sync policy. No optimizer or
        training cursor is consumed. Arbitrary user forward side effects are not
        rolled back; custom modules must honor eval/no_grad semantics. A distributed
        execution failure is terminal for the job, not a retryable transaction.
        """
        import torch
        from torch.distributed.fsdp import FSDPModule
        from torch.nn.parallel import DistributedDataParallel

        modes = [
            (module, module.training) for module in self.execution_module.modules()
        ]
        normalization, scale = self._normalization_count, self._loss_scale
        wrapper = self.execution_module
        sync_policy = (
            (wrapper.require_forward_param_sync, wrapper.require_backward_grad_sync)
            if isinstance(wrapper, DistributedDataParallel)
            else None
        )
        try:
            with (
                stage_rng_context(self.device),
                torch.no_grad(),
                autocast_context("fp32", self.device),
            ):
                self.execution_module.eval()
                self._prepare_step(inputs, targets)
                return self._execute_step(
                    inputs, targets, return_outputs=return_outputs, backward=False
                )
        finally:
            for module, training in modes:
                module.training = training
            self._normalization_count, self._loss_scale = normalization, scale
            if sync_policy is not None:
                (
                    wrapper.require_forward_param_sync,
                    wrapper.require_backward_grad_sync,
                ) = sync_policy
            if isinstance(wrapper, FSDPModule):
                # Root FSDP retains unsharded parameters after a no-grad forward;
                # expose the optimizer-owned shards and their gradients again.
                wrapper.reshard()

    def _prepare_step(self, inputs: Any, targets: Any) -> None:
        """Agree on preflight errors and DP-only counts before any model work."""
        import torch
        import torch.distributed as dist

        error = None
        count = torch.zeros((), dtype=torch.int64, device=self.device)
        try:
            expected_batch = self.input_shape[0] * self.config.microbatches
            if inputs.shape[0] != expected_batch or targets.shape[0] != expected_batch:
                raise ValueError(
                    "batch size must equal example microbatch * microbatches"
                )
            if inputs.device != self.device or targets.device != self.device:
                raise ValueError("inputs and targets must be on the stage device")
            if self.pp_rank == 0 and (
                tuple(inputs.shape[1:]) != self.input_shape[1:]
                or inputs.dtype != self.input_dtype
            ):
                raise ValueError(
                    "input shape/dtype differs from the fixed stage example"
                )
            if self.pp_rank == 0:
                validate_inputs = getattr(self.module, "validate_inputs", None)
                if validate_inputs is not None:
                    validate_inputs(inputs)
            if self.summed_loss is not None and self.pp_rank == self.config.pp_size - 1:
                count = self.summed_loss.normalization_count(targets)
                if (
                    not isinstance(count, torch.Tensor)
                    or count.ndim != 0
                    or count.dtype != torch.int64
                    or count.device != self.device
                    or count.item() < 0
                ):
                    raise ValueError(
                        "normalization_count must return a nonnegative device int64 scalar"
                    )
        except Exception as exc:
            error = exc
        failed = torch.tensor(int(error is not None), device=self.device)
        if self.config.world_size > 1:
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            raise ValueError(
                f"Parallel step preflight failed: {error or 'another rank rejected its batch'}"
            ) from error
        if self.summed_loss is None:
            return
        if self.pp_rank == self.config.pp_size - 1 and self.config.dp_size > 1:
            dist.all_reduce(count, group=self.mesh["dp"].get_group())
        if self.config.pp_size > 1:
            source = (
                self.dp_rank * self.config.pp_size + self.config.pp_size - 1
            ) * self.config.tp_size + self.tp_rank
            dist.broadcast(count, src=source, group=self.mesh["pp"].get_group())
        # Counts are already global across DP. Do not sum replicated TP/PP counts.
        bounds = torch.stack((count, -count))
        if self.config.world_size > 1:
            dist.all_reduce(bounds, op=dist.ReduceOp.MAX)
        maximum, negative_minimum = bounds.tolist()
        if maximum <= 0 or maximum != -negative_minimum:
            raise ValueError(
                "Global normalization_count must be positive and agree across ranks"
            )
        self._normalization_count = maximum
        # DDP/FSDP2 average gradients across DP, but not across TP or PP.
        self._loss_scale = self.config.dp_size / self._normalization_count

    def save_checkpoint(
        self,
        directory: Any,
        optimizer: Any,
        *,
        step: int,
        runtime: Any = None,
        checkpoint_format: str = "rank",
    ) -> None:
        """Save a new, same-topology checkpoint; all ranks must participate."""
        from .distributed_checkpoint import save_checkpoint

        save_checkpoint(
            self,
            directory,
            optimizer,
            step=step,
            runtime=runtime,
            checkpoint_format=checkpoint_format,
        )

    def load_checkpoint(
        self, directory: Any, optimizer: Any, *, runtime: Any = None
    ) -> int:
        """Load a trusted local checkpoint; topology changes are rejected."""
        from .distributed_checkpoint import load_checkpoint

        return load_checkpoint(self, directory, optimizer, runtime=runtime)

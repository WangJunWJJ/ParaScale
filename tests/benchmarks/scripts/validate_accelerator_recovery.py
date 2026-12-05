# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Bounded, fresh-process FP32 rank-checkpoint qualification (no DCP).

Launch reference, resume, corrupt separately with identical topology/output_root:
  timeout -k 15s 300s torchrun --standalone --nproc_per_node=4 \
    tests/benchmarks/scripts/validate_accelerator_recovery.py cuda 2 2 1 \
    reference /remote/results/cuda-dp2-tp2-pp1
Set PARASCALE_TEST_SCHEDULE=gpipe or 1f1b consistently across launches.
Add --dtensor-rng to all three launches to qualify native TP2 RNG recovery.
Use a new output_root per matrix cell/run. Only collect */rank*.json; checkpoint
and expected/*.pt are trusted local artifacts and must remain on the remote host.
"""

import argparse
import copy
import json
import math
import os
import shutil
import socket
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

from parascale.parallel import DistributedParallelConfig
from parascale.parallel.execution import DistributedTrainer
from tests.benchmarks.tools.parallel_numerics import compare_training_tensor

RECOVERY_RTOL = 1e-6
RECOVERY_ATOL = 1e-8


class RuntimeParticipant:
    """A committed input cursor, strictly bound to every Adam update counter."""

    def __init__(self):
        self.cursor = 0

    def identity(self, optimizer):
        if not isinstance(optimizer, torch.optim.AdamW):
            raise ValueError("Expected AdamW")
        return {"kind": "accelerator_recovery_cursor", "version": 1}

    def capture(self):
        return {"cursor": self.cursor}

    def validate(self, state, *, step, optimizer_state):
        if (
            not isinstance(state, dict)
            or set(state) != {"cursor"}
            or type(state["cursor"]) is not int
            or state["cursor"] != step
            or not 1 <= step <= 4
        ):
            raise ValueError("Runtime cursor is not bound to checkpoint step")
        slots = optimizer_state["state"]
        count = sum(len(group["params"]) for group in optimizer_state["param_groups"])
        if not count or len(slots) != count:
            raise ValueError("Missing optimizer moments")
        for slot in slots.values():
            if not {"step", "exp_avg", "exp_avg_sq"} <= slot.keys():
                raise ValueError("Incomplete AdamW state")
            if slot["step"].item() != step:
                raise ValueError("AdamW step differs from runtime cursor")

    def restore(self, state):
        self.cursor = state["cursor"]


def cpu_local(value):
    """Never serialize DTensor meshes in baseline artifacts or gather shards."""
    if isinstance(value, torch.Tensor):
        if hasattr(value, "to_local"):
            value = value.to_local()
        result = value.detach().cpu().clone()
        if not torch.isfinite(result).all():
            raise AssertionError("Nonfinite state tensor")
        return result
    if isinstance(value, dict):
        return {key: cpu_local(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_local(child) for child in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise AssertionError("Nonfinite scalar")
    return copy.deepcopy(value)


def compare_tree(actual, expected, *, exact=True, path="state"):
    """Exact metadata/RNG; declared tight allclose gate for recovery FP tensors."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            raise AssertionError(f"{path}: expected tensor")
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError(f"{path}: tensor schema mismatch")
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            raise AssertionError(f"{path}: nonfinite tensor")
        if exact or not expected.is_floating_point():
            if not torch.equal(actual, expected):
                raise AssertionError(f"{path}: exact mismatch")
        else:
            torch.testing.assert_close(
                actual, expected, rtol=RECOVERY_RTOL, atol=RECOVERY_ATOL, msg=path
            )
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"{path}: keys mismatch")
        for key in expected:
            compare_tree(actual[key], expected[key], exact=exact, path=f"{path}.{key}")
    elif isinstance(expected, (tuple, list)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise AssertionError(f"{path}: sequence mismatch")
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare_tree(left, right, exact=exact, path=f"{path}[{index}]")
    elif actual != expected:
        raise AssertionError(f"{path}: {actual!r} != {expected!r}")


def assert_binding(model, optimizer, identities):
    parameters = list(model.parameters())
    optimized = [p for group in optimizer.param_groups for p in group["params"]]
    if (
        [id(p) for p in parameters] != identities
        or len(optimized) != len(parameters)
        or {id(p) for p in optimized} != set(identities)
    ):
        raise AssertionError("Parameter identity/optimizer binding changed")


def dtensor_tracker_snapshot():
    """Read native tracker state independently of production checkpoint helpers."""
    from torch.distributed.tensor import _random

    tracker = _random._rng_tracker
    if tracker is None:
        raise AssertionError("DTensor tracker must be explicitly initialized")
    separate = hasattr(tracker, "rng_states")
    states = (
        tracker.rng_states
        if separate
        else {"parallel-rng": tracker._get_device_state()}
    )
    if not states or "parallel-rng" not in states:
        raise AssertionError("DTensor tracker has no initialized parallel state")
    return cpu_local(
        {
            "tracker": type(tracker).__name__,
            "format": "separate" if separate else "device-generator",
            "enabled": tracker.distribute_region_enabled,
            "states": states,
        }
    )


def dtensor_tracker_summary(state):
    return {
        **state,
        "states": {name: value.tolist() for name, value in state["states"].items()},
    }


def snapshot(trainer, optimizer, runtime):
    device = trainer.device
    state = cpu_local(
        {
            "model": trainer.module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "runtime": runtime.capture(),
            "grads": {name: p.grad for name, p in trainer.module.named_parameters()},
            "modes": [module.training for module in trainer.execution_module.modules()],
            "cpu_rng": torch.get_rng_state(),
            device.type + "_rng": getattr(torch, device.type).get_rng_state(device),
        }
    )
    if trainer.loss_fn.dtensor_mesh is not None:
        state["dtensor_rng"] = dtensor_tracker_snapshot()
    return state


class ProbeLoss(torch.nn.MSELoss):
    """Consume both RNG streams so eval preservation is not a vacuous check."""

    fail = False
    dtensor_mesh = None

    def forward(self, inputs, targets):
        # PP loss runs only on the last stage. Training CPU RNG must remain
        # aligned across stages because it generates the next global batch.
        if not torch.is_grad_enabled():
            torch.rand(1)
        torch.rand(1, device=inputs.device)
        factor = None
        if self.dtensor_mesh is not None:
            from torch.distributed.tensor import Replicate, rand

            # Replicated noise keeps TP replicas' gradients identical. The native
            # DTensor factory consumes its tracker, unlike an ordinary local rand.
            noise = rand(
                16,
                device_mesh=self.dtensor_mesh,
                placements=[Replicate()],
                dtype=torch.float32,
            ).to_local()
            if torch.is_grad_enabled():
                factor = 1.0 + 0.01 * noise.mean()
        if self.fail:
            raise RuntimeError("intentional recovery-validation loss exception")
        loss = super().forward(inputs, targets)
        return loss if factor is None else loss * factor


def check_eval(
    trainer,
    optimizer,
    runtime,
    loss_fn,
    inputs,
    targets,
    identities,
    *,
    reference=None,
    full_inputs=None,
    full_targets=None,
):
    before = snapshot(trainer, optimizer, runtime)
    result = trainer.evaluate(inputs, targets, return_outputs=True)
    compare_tree(snapshot(trainer, optimizer, runtime), before)
    assert_binding(trainer.module, optimizer, identities)
    checks = {"state_preserved": True}
    if loss_fn.dtensor_mesh is not None:
        checks["dtensor_rng"] = dtensor_tracker_summary(before["dtensor_rng"])
    if not math.isfinite(result.loss):
        raise AssertionError("Nonfinite evaluation loss")
    if reference is not None:
        with torch.no_grad():
            expected = reference(full_inputs)
            expected_loss = torch.nn.functional.mse_loss(expected, full_targets)
        checks["loss"] = compare_training_tensor(
            torch.tensor(result.loss), expected_loss.cpu(), "loss"
        )
        if trainer.pp_rank == trainer.config.pp_size - 1:
            start = trainer.dp_rank * inputs.shape[0]
            output = result.output
            if hasattr(output, "full_tensor"):
                output = output.full_tensor()
            checks["output"] = compare_training_tensor(
                output, expected[start : start + inputs.shape[0]], "output"
            )
        if not all(
            checks[key]["passed"] for key in ("loss", "output") if key in checks
        ):
            raise AssertionError(f"Unsharded evaluation mismatch: {checks}")
    if trainer.config.world_size == 1:
        loss_fn.fail = True
        try:
            try:
                trainer.evaluate(inputs, targets, return_outputs=True)
            except RuntimeError as error:
                if "intentional recovery-validation loss exception" not in str(error):
                    raise
            else:
                raise AssertionError("Expected loss exception was not raised")
        finally:
            loss_fn.fail = False
        compare_tree(snapshot(trainer, optimizer, runtime), before)
        assert_binding(trainer.module, optimizer, identities)
        checks["loss_exception"] = "passed"
    else:
        checks["loss_exception"] = (
            "skipped: distributed execution exceptions are terminal"
        )
    return checks


def prepare_corrupt_copy(checkpoint, destination, rank):
    error = None
    if rank == 0:
        try:
            # copytree rejects an existing destination; never overwrite a prior run.
            shutil.copytree(checkpoint, destination)
            manifest = json.loads((destination / "manifest.json").read_text())
            entry = manifest["files"][0]
            if entry["path"] != "rank-00000.pt":
                raise ValueError("Unexpected rank-zero checkpoint path")
            path = destination / entry["path"]
            with path.open("r+b") as stream:
                original = stream.read(1)
                if not original:
                    raise ValueError("Empty checkpoint")
                stream.seek(0)
                stream.write(bytes([original[0] ^ 1]))
                stream.flush()
                os.fsync(stream.fileno())
        except Exception as exc:
            error = repr(exc)
    errors = [error]
    dist.broadcast_object_list(errors, src=0)
    if errors[0]:
        raise RuntimeError(f"Corrupt-copy setup failed: {errors[0]}")


def run(args, rank, device, summary):
    config = DistributedParallelConfig(
        dp_size=args.dp,
        tp_size=args.tp,
        pp_size=args.pp,
        pipeline_schedule=os.environ.get("PARASCALE_TEST_SCHEDULE", "gpipe"),
    )
    config.validate_world_size(dist.get_world_size())
    if args.pp not in (1, 2) or 8 % args.dp or (8 // args.dp) % config.microbatches:
        raise ValueError("Require PP=1/2 and DP batch divisible by microbatches")
    dp_rank, pp_rank, _ = config.coordinates(rank)
    batch = 8 // args.dp
    selection = slice(dp_rank * batch, (dp_rank + 1) * batch)
    checkpoint = args.output_root / "checkpoint_step2"
    expected_path = args.output_root / "expected" / f"rank{rank}.pt"
    summary.update(
        layout={"dp": args.dp, "tp": args.tp, "pp": args.pp},
        schedule=config.pipeline_schedule,
        checkpoint=str(checkpoint),
        recovery_gate={
            "rtol": RECOVERY_RTOL,
            "atol": RECOVERY_ATOL,
            "rng_cursor_metadata": "exact",
        },
    )
    torch.manual_seed(42)
    reference = torch.nn.Sequential(
        *[
            torch.nn.Sequential(
                torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16)
            )
            for _ in range(2)
        ]
    ).to(device)
    names = list(reference._modules)
    if args.pp == 2:
        names = names[pp_rank : pp_rank + 1]
    model = torch.nn.Sequential(
        OrderedDict(
            (name, copy.deepcopy(reference.get_submodule(name))) for name in names
        )
    )
    plan = {}
    if args.tp > 1:
        for name in names:
            plan.update(
                {name + ".0": ColwiseParallel(), name + ".2": RowwiseParallel()}
            )
    loss_fn = ProbeLoss()
    probe_context = {"dtensor_rng": True} if args.dtensor_rng else {}
    trainer = DistributedTrainer(
        model,
        config,
        torch.ones(batch // config.microbatches, 16, device=device),
        loss_fn,
        tensor_plan=plan,
        precision="fp32",
        checkpoint_context={
            "model": "two-MLP-16-32-16-GELU-v1",
            "loss": "mean-MSE-RNG-probe-v1",
            "data": "CPU-randn-global-batch8-width16-DP-only-v1",
            "tokenizer": "none",
            "precision": "fp32",
            **probe_context,
        },
    )
    if args.dtensor_rng:
        from torch.distributed.tensor import _random

        loss_fn.dtensor_mesh = trainer.mesh["tp"]
        _random.manual_seed(5678, loss_fn.dtensor_mesh)
        initial_tracker = dtensor_tracker_snapshot()
        if not initial_tracker["enabled"]:
            raise AssertionError("DTensor distribute region is disabled")
        summary["dtensor_rng"] = {
            "initial": dtensor_tracker_summary(initial_tracker),
            "steps": {},
        }
    # Construction above establishes process groups, DeviceMesh and shard layouts
    # before trusted rank checkpoint deserialization in every fresh process.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
    identities = [id(p) for p in model.parameters()]
    runtime = RuntimeParticipant()
    initial = cpu_local(model.state_dict())
    # Mixed modes and populated gradients make evaluation preservation meaningful.
    next(
        module for module in model.modules() if isinstance(module, torch.nn.GELU)
    ).eval()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    eval_inputs = torch.linspace(-1, 1, 128).reshape(8, 16).to(device)
    eval_targets = eval_inputs.flip(1).contiguous()
    summary["initial_eval"] = check_eval(
        trainer,
        optimizer,
        runtime,
        loss_fn,
        eval_inputs[selection],
        eval_targets[selection],
        identities,
        reference=reference,
        full_inputs=eval_inputs,
        full_targets=eval_targets,
    )
    del reference
    baseline_identity = {
        "layout": summary["layout"],
        "schedule": config.pipeline_schedule,
        "accelerator": args.accelerator,
        "rank": rank,
        **probe_context,
    }
    checkpoint_tracker = None
    expected = None
    if args.mode != "reference":
        expected = torch.load(expected_path, map_location="cpu", weights_only=True)
        if expected["identity"] != baseline_identity:
            raise AssertionError("Baseline identity mismatch")
        if expected["process"] == [socket.gethostname(), os.getpid()]:
            raise AssertionError("Recovery requires a fresh process")
        # Deliberately perturb fresh-process state: load must restore both streams.
        torch.manual_seed(9000 + rank)
        if args.dtensor_rng:
            _random.manual_seed(9876 + pp_rank, loss_fn.dtensor_mesh)
            perturbed = dtensor_tracker_snapshot()
            checkpoint_tracker = expected["checkpoint_dtensor_rng"]
            if all(
                torch.equal(perturbed["states"][name], value)
                for name, value in checkpoint_tracker["states"].items()
            ):
                raise AssertionError("DTensor tracker perturbation was ineffective")
            summary["dtensor_rng"]["before_load"] = dtensor_tracker_summary(perturbed)
        if args.mode == "corrupt":
            restored = trainer.load_checkpoint(checkpoint, optimizer, runtime=runtime)
            if restored != 2 or runtime.cursor != 2:
                raise AssertionError("Corruption probe did not restore step2 first")
            runtime.validate(
                runtime.capture(), step=2, optimizer_state=optimizer.state_dict()
            )
            summary["restored_step"] = restored
            if args.dtensor_rng:
                compare_tree(dtensor_tracker_snapshot(), checkpoint_tracker)
                summary["dtensor_rng"]["restored"] = dtensor_tracker_summary(
                    checkpoint_tracker
                )
            destination = args.output_root / "checkpoint_step2_corrupt"
            prepare_corrupt_copy(checkpoint, destination, rank)
            before = snapshot(trainer, optimizer, runtime)
            try:
                trainer.load_checkpoint(destination, optimizer, runtime=runtime)
            except RuntimeError as error:
                if "checksum mismatch" not in str(error):
                    raise
                summary["checksum_error"] = str(error)
            else:
                raise AssertionError("Corrupt checkpoint unexpectedly loaded")
            compare_tree(snapshot(trainer, optimizer, runtime), before)
            assert_binding(model, optimizer, identities)
            summary.update(
                corrupt_checkpoint=str(destination),
                state_preserved=True,
                updates=0,
                expected_rejection=True,
            )
            return
        restored = trainer.load_checkpoint(checkpoint, optimizer, runtime=runtime)
        if restored != 2 or runtime.cursor != 2:
            raise AssertionError("Did not restore step2/cursor2")
        runtime.validate(
            runtime.capture(), step=2, optimizer_state=optimizer.state_dict()
        )
        assert_binding(model, optimizer, identities)
        summary["restored_step"] = restored
        if args.dtensor_rng:
            compare_tree(dtensor_tracker_snapshot(), checkpoint_tracker)
            summary["dtensor_rng"]["restored"] = dtensor_tracker_summary(
                checkpoint_tracker
            )
    else:
        torch.manual_seed(1234)
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        if expected_path.exists() or checkpoint.exists():
            raise FileExistsError("Use a fresh output_root for reference")
    losses = {}
    updates = 0
    for step in range(runtime.cursor + 1, 5):
        inputs = torch.randn(8, 16).to(device)
        targets = torch.randn(8, 16).to(device)
        optimizer.zero_grad(set_to_none=True)
        tracker_before = dtensor_tracker_snapshot() if args.dtensor_rng else None
        result = trainer.forward_backward(inputs[selection], targets[selection])
        if args.dtensor_rng:
            tracker_after = dtensor_tracker_snapshot()
            if pp_rank == args.pp - 1 and all(
                torch.equal(tracker_after["states"][name], value)
                for name, value in tracker_before["states"].items()
            ):
                raise AssertionError("Training did not advance DTensor RNG")
            summary["dtensor_rng"]["steps"][str(step)] = dtensor_tracker_summary(
                tracker_after
            )
        if not math.isfinite(result.loss):
            raise AssertionError("Nonfinite training loss")
        optimizer.step()
        runtime.cursor = step
        updates += 1
        assert_binding(model, optimizer, identities)
        runtime.validate(
            runtime.capture(), step=step, optimizer_state=optimizer.state_dict()
        )
        cpu_local(optimizer.state_dict())
        if step >= 3:
            losses[str(step)] = torch.tensor(result.loss, dtype=torch.float64)
        if args.mode == "reference" and step == 2:
            if args.dtensor_rng:
                checkpoint_tracker = dtensor_tracker_snapshot()
            trainer.save_checkpoint(
                checkpoint, optimizer, step=2, runtime=runtime, checkpoint_format="rank"
            )
    if updates != (4 if args.mode == "reference" else 2) or runtime.cursor != 4:
        raise AssertionError("Missing training updates")
    current = cpu_local(model.state_dict())
    if all(torch.equal(current[key], initial[key]) for key in initial):
        raise AssertionError("Training did not change any local parameters")
    moments = [cpu_local(slot["exp_avg"]) for slot in optimizer.state.values()]
    if not moments or not any(torch.count_nonzero(moment).item() for moment in moments):
        raise AssertionError("AdamW moments are empty/zero")
    summary["final_eval"] = check_eval(
        trainer,
        optimizer,
        runtime,
        loss_fn,
        eval_inputs[selection],
        eval_targets[selection],
        identities,
    )
    state = snapshot(trainer, optimizer, runtime)
    if args.mode == "reference":
        torch.save(
            {
                "identity": baseline_identity,
                "process": [socket.gethostname(), os.getpid()],
                "state": state,
                "losses": losses,
                **(
                    {"checkpoint_dtensor_rng": checkpoint_tracker}
                    if args.dtensor_rng
                    else {}
                ),
            },
            expected_path,
        )
    else:
        for key in state:
            compare_tree(
                state[key],
                expected["state"][key],
                exact=key not in ("model", "optimizer", "grads"),
                path=key,
            )
        if set(losses) != {"3", "4"} or set(expected["losses"]) != {"3", "4"}:
            raise AssertionError("Missing step3/4 loss evidence")
        compare_tree(losses, expected["losses"], exact=False, path="losses")
        summary["recovery_matched"] = True
    summary.update(
        updates=updates,
        final_cursor=runtime.cursor,
        losses={step: loss.item() for step, loss in losses.items()},
        expected_artifact=str(expected_path),
        parameter_identity=True,
        nonzero_moments=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accelerator", choices=("cuda", "npu"))
    for dimension in ("dp", "tp", "pp"):
        parser.add_argument(dimension, type=int)
    parser.add_argument("mode", choices=("reference", "resume", "corrupt"))
    parser.add_argument("output_root", type=Path)
    parser.add_argument(
        "--dtensor-rng",
        action="store_true",
        help="Exercise native DTensor RNG recovery; requires TP=2",
    )
    args = parser.parse_args(argv)
    if args.dtensor_rng and args.tp != 2:
        parser.error("--dtensor-rng requires TP=2")
    return args


def main():
    args = parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.accelerator == "npu":
        import torch_npu  # noqa: F401
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    getattr(torch, args.accelerator).set_device(local_rank)
    if args.accelerator == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.accelerator, local_rank)
    args.output_root = args.output_root.resolve()
    output = args.output_root / args.mode / f"rank{rank}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "rank": rank,
        "mode": args.mode,
        "accelerator": args.accelerator,
        "status": "failed",
    }
    try:
        dist.init_process_group(
            "hccl" if args.accelerator == "npu" else "nccl",
            timeout=timedelta(seconds=180),
        )
        run(args, rank, device, summary)
        # No rank may publish success before every rank completes its assertions.
        dist.barrier()
        summary["status"] = "passed"
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        output.write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "rank": rank,
                    "mode": args.mode,
                    "status": summary["status"],
                    "summary": str(output),
                }
            ),
            flush=True,
        )
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

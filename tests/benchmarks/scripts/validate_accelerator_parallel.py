# -*- coding: utf-8 -*-
# @Time : 2026/11/30 下午8:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""GPU/NPU parallel numerical qualification against unsharded FP32 training."""

import copy
import json
import os
import sys
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

from parascale.parallel import DistributedParallelConfig
from parascale.parallel.execution import DistributedTrainer
from tests.benchmarks.tools.parallel_numerics import compare_training_tensor


def main():
    rank = int(os.environ["RANK"])
    accelerator, dp, tp, pp, output = sys.argv[1:]
    if accelerator == "npu":
        import torch_npu  # noqa: F401
    getattr(torch, accelerator).set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device(accelerator, int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "hccl" if accelerator == "npu" else "nccl", timeout=timedelta(seconds=180)
    )
    config = DistributedParallelConfig(
        dp_size=int(dp),
        tp_size=int(tp),
        pp_size=int(pp),
        pipeline_schedule=os.environ.get("PARASCALE_TEST_SCHEDULE", "gpipe"),
    )
    dp_rank, pp_rank, _ = config.coordinates(rank)
    batch = 8 // config.dp_size
    rows = []
    try:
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
        if config.pp_size == 2:
            names = names[pp_rank : pp_rank + 1]
        model = torch.nn.Sequential(
            OrderedDict(
                (name, copy.deepcopy(reference.get_submodule(name))) for name in names
            )
        )
        plan = {}
        if config.tp_size > 1:
            for name in names:
                plan.update(
                    {name + ".0": ColwiseParallel(), name + ".2": RowwiseParallel()}
                )
        trainer = DistributedTrainer(
            model,
            config,
            torch.ones(batch // 2, 16, device=device),
            torch.nn.MSELoss(),
            tensor_plan=plan,
        )
        optimizer_name = os.environ.get("PARASCALE_TEST_OPTIMIZER", "sgd")
        optimizer_type = {"sgd": torch.optim.SGD, "adamw": torch.optim.AdamW}[
            optimizer_name
        ]
        optimizer = optimizer_type(model.parameters(), lr=0.01, foreach=False)
        control = optimizer_type(reference.parameters(), lr=0.01, foreach=False)

        def full(value):
            return value.full_tensor() if hasattr(value, "full_tensor") else value

        for step in range(4):
            inputs = torch.randn(8, 16).to(device)
            target = torch.randn(8, 16).to(device)
            optimizer.zero_grad()
            control.zero_grad()
            expected = reference(inputs)
            loss = torch.nn.functional.mse_loss(expected, target)
            loss.backward()
            start, end = dp_rank * batch, (dp_rank + 1) * batch
            result = trainer.forward_backward(
                inputs[start:end], target[start:end], return_outputs=True
            )
            optimized = {
                id(parameter)
                for group in optimizer.param_groups
                for parameter in group["params"]
            }
            if optimized != {id(parameter) for parameter in model.parameters()}:
                raise AssertionError("Optimizer references stale stage parameters")
            checks = {
                "loss": compare_training_tensor(
                    torch.tensor(result.loss), loss.detach().cpu(), "loss"
                )
            }
            if pp_rank == config.pp_size - 1:
                checks["output"] = compare_training_tensor(
                    result.output, expected[start:end], "output"
                )
            for name, parameter in model.named_parameters():
                baseline = reference.get_parameter(name)
                checks[name + ".grad"] = compare_training_tensor(
                    full(parameter.grad), baseline.grad, "gradient"
                )
            optimizer.step()
            control.step()
            for name, parameter in model.named_parameters():
                baseline = reference.get_parameter(name)
                checks[name + ".parameter"] = compare_training_tensor(
                    full(parameter), baseline, "parameter"
                )
                if optimizer.state[parameter].keys() != control.state[baseline].keys():
                    raise AssertionError(f"Optimizer state keys differ for {name}")
                for state_name, value in optimizer.state[parameter].items():
                    checks[name + "." + state_name] = compare_training_tensor(
                        full(value),
                        control.state[baseline][state_name],
                        state_name,
                    )
            rows.append({"step": step, "checks": checks})
        passed = all(
            check["passed"] for row in rows for check in row["checks"].values()
        )
        payload = {
            "rank": rank,
            "status": "passed" if passed else "failed",
            "steps": rows,
            "optimizer": optimizer_name,
            "schedule": config.pipeline_schedule,
            "layout": {
                "dp": config.dp_size,
                "tp": config.tp_size,
                "pp": config.pp_size,
            },
        }
        Path(output, f"rank{rank}.json").write_text(json.dumps(payload, indent=2))
        print(json.dumps({"rank": rank, "passed": passed}), flush=True)
        if not passed:
            raise AssertionError("Parallel numerical comparison failed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

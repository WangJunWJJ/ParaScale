# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午9:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Pinned Ascend stage policy; extension loading stays local and lazy."""

backend = "hccl"
metric_dtype = "float32"
use_device_id = False
rng_key = "npu_rng"


def validate(torch, config, precision):
    import torch_npu

    if (
        torch.__version__.split("+")[0] != "2.7.1"
        or torch_npu.__version__.split("+")[0] != "2.7.1.post4"
    ):
        raise RuntimeError(
            "NPU stages require torch==2.7.1 and torch-npu==2.7.1.post4"
        )
    if (config.dp_size, config.tp_size, config.pp_size) not in {
        (1, 1, 1), (2, 1, 1), (4, 1, 1), (1, 2, 1), (1, 1, 2),
        (2, 2, 1), (2, 1, 2), (1, 2, 2), (2, 2, 2),
    } or precision != "fp32":
        raise ValueError(
            "NPU stages require an admitted single/DP/TP/PP/2D/3D layout with FP32"
        )


def synchronize(torch, device):
    torch.npu.synchronize(device)


def runtime_identity():
    import torch_npu

    return {"accelerator": "npu", "torch_npu": str(torch_npu.__version__)}


def require_operation(operation):
    if operation == "DCP checkpoint":
        raise ValueError(f"NPU stage {operation} is not yet supported")

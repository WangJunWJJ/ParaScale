# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午9:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Pinned CUDA stage policy."""

backend = "nccl"
metric_dtype = "float64"
use_device_id = True
rng_key = "cuda_rng"


def validate(torch, config, precision):
    if torch.__version__.split("+")[0] != "2.9.1":
        raise RuntimeError(
            "DistributedTrainer requires the tested torch==2.9.1 runtime; install parascale[parallel]"
        )


def synchronize(torch, device):
    torch.cuda.synchronize(device)


def runtime_identity():
    return {}


def require_operation(operation):
    pass

# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午9:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""CPU helper fallback for tests, never an admitted stage training runtime."""

backend = "gloo"
metric_dtype = "float64"
use_device_id = False
rng_key = "cuda_rng"


def validate(torch, config, precision):
    raise ValueError("DistributedTrainer currently requires CUDA/NCCL or NPU/HCCL")


def synchronize(torch, device):
    pass


def runtime_identity():
    return {}


def require_operation(operation):
    pass

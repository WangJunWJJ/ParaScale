# -*- coding: utf-8 -*-
# @Time : 2026/11/28 下午7:07
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""FSDP device binding before construction, without accelerator dependencies."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from parascale.runtime.backends import fsdp as fsdp_backend


class Device:
    def __init__(self, value):
        self.type, _, index = value.partition(":")
        self.index = int(index) if index else None

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"


@pytest.fixture
def fsdp_environment(monkeypatch):
    def make(accelerator):
        events = []
        torch = ModuleType("torch")
        torch.device = Device
        torch.float16 = "float16"
        torch.bfloat16 = "bfloat16"
        for name in ("cuda", "npu"):
            setattr(
                torch,
                name,
                SimpleNamespace(
                    is_available=lambda name=name: accelerator == name,
                    device_count=lambda: 2,
                    set_device=Mock(
                        side_effect=lambda rank, name=name: events.append((name, rank))
                    ),
                ),
            )
        model = SimpleNamespace(weight=SimpleNamespace(device=Device("cpu")))
        model.parameters = lambda: iter([model.weight])
        optimizer = SimpleNamespace(param_groups=[{"params": [model.weight]}])

        def construct(module, **kwargs):
            events.append(("fsdp", kwargs["device_id"]))
            # Simulate FSDP's constructor-owned CPU parameter placement.
            device = kwargs["device_id"] or module.weight.device
            module.weight.device = device
            parameter = (
                module.weight
                if kwargs["use_orig_params"]
                else SimpleNamespace(device=device)
            )
            return SimpleNamespace(module=module, parameters=lambda: iter([parameter]))

        fsdp = ModuleType("torch.distributed.fsdp")
        fsdp.FullyShardedDataParallel = Mock(side_effect=construct)
        fsdp.CPUOffload = lambda **kwargs: SimpleNamespace(**kwargs)
        fsdp.MixedPrecision = lambda **kwargs: SimpleNamespace(**kwargs)
        fsdp.ShardingStrategy = SimpleNamespace(
            FULL_SHARD="full_shard",
            SHARD_GRAD_OP="shard_grad_op",
            NO_SHARD="no_shard",
            HYBRID_SHARD="hybrid_shard",
        )
        wrap = ModuleType("torch.distributed.fsdp.wrap")
        wrap.size_based_auto_wrap_policy = Mock()
        distributed = ModuleType("torch.distributed")
        distributed.fsdp = fsdp
        torch.distributed = distributed
        fsdp.wrap = wrap
        for module in (torch, distributed, fsdp, wrap):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setitem(sys.modules, "torch_npu", None)
        monkeypatch.setattr(fsdp_backend, "_require_torch", lambda: torch)
        return SimpleNamespace(
            torch=torch, fsdp=fsdp, model=model, optimizer=optimizer, events=events
        )

    return make


@pytest.mark.parametrize("accelerator", ["npu", "cuda", "cpu"])
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("use_orig_params", [True, False])
def test_fsdp_binds_device_before_wrapping_and_preserves_optimizer_contract(
    fsdp_environment,
    accelerator,
    precision,
    use_orig_params,
):
    env = fsdp_environment(accelerator)
    original_parameter = env.model.weight
    config = SimpleNamespace(precision=precision, fsdp_use_orig_params=use_orig_params)
    backend = fsdp_backend.FSDPTrainingBackend(
        model=env.model,
        optimizer=env.optimizer,
        config=config,
        local_rank=1,
    )

    wrapped, optimizer = backend.setup()

    args, kwargs = env.fsdp.FullyShardedDataParallel.call_args
    assert args == (env.model,)
    if accelerator == "cpu":
        assert kwargs["device_id"] is None
        assert env.events == [("fsdp", None)]
        expected_device = "cpu"
    else:
        expected_device = f"{accelerator}:1"
        assert str(kwargs["device_id"]) == expected_device
        assert env.events[0] == (accelerator, 1)
        assert env.events[1][0] == "fsdp"
    assert str(next(wrapped.parameters()).device) == expected_device
    assert backend.model is wrapped
    assert optimizer is backend.optimizer is env.optimizer
    assert optimizer.param_groups[0]["params"][0] is original_parameter
    if use_orig_params:
        assert next(wrapped.parameters()) is original_parameter
    else:
        # TrainEngine retains ownership of rebuilding optimizers after wrapping.
        assert next(wrapped.parameters()) is not original_parameter
    assert kwargs["use_orig_params"] is use_orig_params
    assert kwargs["cpu_offload"].offload_params is False
    if precision == "fp32":
        assert kwargs["mixed_precision"] is None
    else:
        dtype = env.torch.float16 if precision == "fp16" else env.torch.bfloat16
        assert vars(kwargs["mixed_precision"]) == {
            "param_dtype": dtype,
            "reduce_dtype": dtype,
            "buffer_dtype": dtype,
        }


def test_npu_invalid_logical_rank_fails_before_fsdp(fsdp_environment):
    env = fsdp_environment("npu")
    backend = fsdp_backend.FSDPTrainingBackend(model=env.model, local_rank=2)
    with pytest.raises(RuntimeError, match="visible logical device count"):
        backend.setup()
    env.fsdp.FullyShardedDataParallel.assert_not_called()


@pytest.mark.parametrize("accelerator", ["npu", "cuda"])
def test_device_binding_errors_do_not_fall_back_to_cpu(fsdp_environment, accelerator):
    env = fsdp_environment(accelerator)
    getattr(env.torch, accelerator).set_device.side_effect = RuntimeError(
        "device bind failed"
    )
    backend = fsdp_backend.FSDPTrainingBackend(model=env.model, local_rank=1)
    with pytest.raises(RuntimeError, match="device bind failed"):
        backend.setup()
    env.fsdp.FullyShardedDataParallel.assert_not_called()


def test_cpu_fsdp_constructor_error_is_preserved(fsdp_environment):
    env = fsdp_environment("cpu")
    env.fsdp.FullyShardedDataParallel.side_effect = RuntimeError(
        "FSDP needs an accelerator"
    )
    with pytest.raises(RuntimeError, match="FSDP needs an accelerator"):
        fsdp_backend.FSDPTrainingBackend(model=env.model).setup()
    assert env.fsdp.FullyShardedDataParallel.call_args.kwargs["device_id"] is None


def test_empty_backend_does_not_probe_or_bind_devices(monkeypatch):
    require_torch = Mock(side_effect=AssertionError("unexpected device probe"))
    monkeypatch.setattr(fsdp_backend, "_require_torch", require_torch)
    optimizer = object()
    assert fsdp_backend.FSDPTrainingBackend(optimizer=optimizer).setup() == (
        None,
        optimizer,
    )

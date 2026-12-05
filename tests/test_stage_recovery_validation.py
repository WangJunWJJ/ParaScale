# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午1:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""CPU boundary tests for CUDA/NPU pretrained stage recovery validation."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
validator = importlib.import_module("tests.benchmarks.scripts.validate_stage_recovery")


def arguments():
    return [
        "--mode",
        "baseline",
        "--model-path",
        "model",
        "--corpus-path",
        "corpus",
        "--checkpoint-dir",
        "checkpoint",
        "--output-dir",
        "output",
    ]


def test_cuda_default_preserves_bf16_and_dcp_selection():
    args = validator.parse_args(arguments() + ["--checkpoint-format", "dcp"])
    assert args.accelerator == "cuda" and args.precision == "bf16"
    assert args.checkpoint_format == "dcp"


@pytest.mark.parametrize(
    "layout",
    [
        (1, 1, 1),
        (2, 1, 1),
        (4, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
        (2, 2, 1),
        (2, 1, 2),
        (1, 2, 2),
        (2, 2, 2),
    ],
)
def test_npu_fp32_rank_layouts(layout):
    argv = arguments() + ["--accelerator", "npu"]
    for name, value in zip(("dp", "tp", "pp"), layout):
        argv += ["--" + name, str(value)]
    args = validator.parse_args(argv)
    assert args.precision == "fp32" and args.checkpoint_format == "rank"


@pytest.mark.parametrize(
    "extra",
    [
        ["--checkpoint-format", "dcp"],
        ["--ddp-comm-hook", "bf16_compress"],
        ["--tp", "4"],
    ],
)
def test_npu_rejects_unsupported_modes_before_device(extra):
    with pytest.raises(SystemExit):
        validator.parse_args(arguments() + ["--accelerator", "npu"] + extra)


@pytest.mark.parametrize(
    "version,plugin,hccl",
    [
        ("2.9.1", "2.7.1.post4", True),
        ("2.7.1", "2.7.1.post3", True),
        ("2.7.1", "2.7.1.post4", False),
    ],
)
def test_npu_software_checks_precede_device_init(monkeypatch, version, plugin, hccl):
    import torch.distributed as dist

    npu = SimpleNamespace(set_device=Mock(side_effect=AssertionError("device touched")))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__version__=plugin))
    monkeypatch.setattr(dist, "is_backend_available", lambda name: hccl)
    with pytest.raises(RuntimeError, match="2.7.1|HCCL"):
        validator.initialize_accelerator(SimpleNamespace(accelerator="npu"), 2)
    npu.set_device.assert_not_called()


@pytest.mark.parametrize("accelerator", ["cuda", "npu"])
def test_device_and_backend_selection(monkeypatch, accelerator):
    import torch.distributed as dist

    api = SimpleNamespace(set_device=Mock())
    monkeypatch.setattr(torch, accelerator, api, raising=False)
    monkeypatch.setattr(
        torch, "device", lambda kind, index: SimpleNamespace(type=kind, index=index)
    )
    monkeypatch.setattr(torch, "__version__", "2.7.1+local")
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(__version__="2.7.1.post4+local")
        if accelerator == "npu"
        else None,
    )
    monkeypatch.setattr(dist, "is_backend_available", lambda name: name == "hccl")
    device, backend = validator.initialize_accelerator(
        SimpleNamespace(accelerator=accelerator), 2
    )
    assert device.type == accelerator and device.index == 2
    api.set_device.assert_called_once_with(device)
    assert backend == ("hccl" if accelerator == "npu" else "nccl")


def test_npu_rng_snapshot_uses_current_device_and_tracker_not_cuda(monkeypatch):
    from parascale.parallel import platform

    device = SimpleNamespace(type="npu", index=3)
    get_state = Mock(return_value=torch.tensor([1, 2], dtype=torch.uint8))
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(get_rng_state=get_state), raising=False
    )
    monkeypatch.setattr(
        torch.cuda, "get_rng_state", Mock(side_effect=AssertionError("CUDA touched"))
    )
    tracker = {"state": torch.arange(16, dtype=torch.uint8), "enabled": True}
    capture = Mock(return_value=tracker)
    monkeypatch.setattr(platform, "capture_dtensor_rng", capture)
    state = validator.device_rng_snapshot(device)
    assert set(state) == {"npu_rng", "dtensor_rng"}
    assert state["dtensor_rng"] is tracker
    get_state.assert_called_once_with(device)
    capture.assert_called_once_with(device)


@pytest.mark.parametrize("damage", [None, "device_rng", "tracker"])
def test_npu_heldout_eval_exactly_preserves_both_rng_states(monkeypatch, damage):
    pytest.importorskip("transformers")
    from parascale.parallel import platform
    from parascale.runtime.training import stage_evaluation

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    device_state = torch.zeros(16, dtype=torch.uint8)
    tracker_state = torch.zeros(16, dtype=torch.uint8)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(get_rng_state=lambda device: device_state.clone()),
        raising=False,
    )
    monkeypatch.setattr(
        torch.cuda, "get_rng_state", Mock(side_effect=AssertionError("CUDA touched"))
    )
    monkeypatch.setattr(
        platform, "capture_dtensor_rng", lambda device: {"state": tracker_state.clone()}
    )
    trainer = SimpleNamespace(
        module=model,
        execution_module=model,
        device=SimpleNamespace(type="npu", index=0),
    )
    cursor = SimpleNamespace(state_dict=lambda: {"position": 0})
    runtime = SimpleNamespace(
        capture=lambda: {"step": 2},
        dataloader=cursor,
        engine=SimpleNamespace(state=SimpleNamespace(global_step=2)),
    )

    def evaluate(*args, **kwargs):
        if damage == "device_rng":
            device_state[0] += 1
        if damage == "tracker":
            tracker_state[0] += 1
        return {"nll": 1.0}

    monkeypatch.setattr(stage_evaluation, "evaluate_stage", evaluate)
    if damage is None:
        result = validator.evaluate_restored_state(
            trainer, optimizer, runtime, cursor, max_batches=1
        )
        assert result["state_before"] == result["state_after"]
    else:
        with pytest.raises((AssertionError, RuntimeError), match="evaluation changed"):
            validator.evaluate_restored_state(
                trainer, optimizer, runtime, cursor, max_batches=1
            )


@pytest.mark.parametrize("accelerator", ["cuda", "npu"])
def test_main_device_boundary_preserves_recovery_trainer_contract(
    monkeypatch, tmp_path, accelerator
):
    pytest.importorskip("transformers")
    import torch.distributed as dist

    from parascale import workloads
    from parascale.parallel import execution

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    argv = arguments() + [
        "--accelerator",
        accelerator,
        "--tp",
        "1",
        "--model-path",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", ["validate", *argv])
    for key in ("RANK", "LOCAL_RANK"):
        monkeypatch.setenv(key, "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    device = SimpleNamespace(type=accelerator, index=0)
    backend = "hccl" if accelerator == "npu" else "nccl"
    monkeypatch.setattr(
        validator, "initialize_accelerator", lambda *args: (device, backend)
    )
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(torch, "use_deterministic_algorithms", Mock())
    monkeypatch.setattr(torch, "zeros", Mock(return_value=object()))
    if accelerator == "npu":
        monkeypatch.setattr(
            torch.cuda, "set_device", Mock(side_effect=AssertionError("CUDA touched"))
        )
        monkeypatch.setattr(
            torch.cuda, "manual_seed", Mock(side_effect=AssertionError("CUDA touched"))
        )
    initialize = Mock()
    destroy = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    stage = SimpleNamespace(to=Mock(), tensor_parallel_plan=lambda: {}, hidden_size=16)
    cursor = SimpleNamespace(
        corpus=SimpleNamespace(
            identity={"corpus": "test"}, manifest={"tokenizer": "test"}
        )
    )
    monkeypatch.setattr(
        workloads,
        "build_causal_lm_stage_components",
        lambda *args, **kwargs: (stage, cursor, object()),
    )
    trainer = Mock(side_effect=RuntimeError("stop before training"))
    monkeypatch.setattr(execution, "DistributedTrainer", trainer)
    with pytest.raises(RuntimeError, match="stop before training"):
        validator.main()
    assert initialize.call_args.args == (backend,)
    assert ("device_id" in initialize.call_args.kwargs) == (accelerator == "cuda")
    assert initialize.call_args.kwargs["timeout"].total_seconds() == 180
    precision = "fp32" if accelerator == "npu" else "bf16"
    assert trainer.call_args.kwargs["precision"] == precision
    assert trainer.call_args.kwargs["checkpoint_context"]["precision"] == precision
    stage.to.assert_called_once_with(device)
    destroy.assert_called_once_with()

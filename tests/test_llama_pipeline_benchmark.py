# -*- coding: utf-8 -*-
# @Time : 2026/11/22 下午6:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""CPU contracts for the source-independent pipeline measurement script."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


def arguments():
    return ["--model", "model", "--data-file", "train.txt", "--output", "out.json"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--dp", "2", "--tp", "2"],
        ["--dp", "0"],
        ["--tp", "3"],
        ["--pp", "1"],
        ["--microbatches", "0"],
        ["--microbatches", "1"],
        ["--global-batch", "0"],
        ["--global-batch", "7"],
        ["--dp", "2", "--global-batch", "6"],
        ["--sequence-length", "1"],
        ["--steps", "0"],
        ["--warmup", "-1"],
        ["--steps", "4", "--warmup", "4"],
        ["--precision", "fp16"],
        ["--cpu-affinity", "-1"],
    ],
)
def test_rejects_invalid_budgets_before_cuda(extra, monkeypatch):
    from tests.benchmarks.scripts.benchmark_llama_pipeline import parse_args

    monkeypatch.setattr(
        torch.cuda, "set_device", lambda *a: pytest.fail("CUDA touched")
    )
    with pytest.raises(SystemExit) as error:
        parse_args(arguments() + extra)
    assert error.value.code == 2


def test_defaults_and_explicit_modes():
    from tests.benchmarks.scripts.benchmark_llama_pipeline import parse_args

    args = parse_args(arguments())
    assert (args.dp, args.tp, args.pp, args.microbatches) == (1, 1, 2, 2)
    assert (args.global_batch, args.sequence_length, args.steps, args.warmup) == (
        16,
        256,
        16,
        4,
    )
    assert args.model == Path("model") and args.data_file == Path("train.txt")
    assert args.cpu_affinity is None and not args.return_outputs
    assert args.precision == "fp32"
    args = parse_args(
        arguments()
        + [
            "--tp",
            "2",
            "--precision",
            "bf16",
            "--return-outputs",
            "--cpu-affinity",
            "2",
            "4",
        ]
    )
    assert args.return_outputs and args.cpu_affinity == [2, 4]
    assert not parse_args(arguments() + ["--no-return-outputs"]).return_outputs


def test_refuses_existing_output(tmp_path):
    from tests.benchmarks.scripts.benchmark_llama_pipeline import parse_args

    path = tmp_path / "result.json"
    path.touch()
    with pytest.raises(SystemExit):
        parse_args(arguments() + ["--output", str(path)])


def test_retention_counts_backing_storage_once_per_container():
    from tests.benchmarks.scripts.benchmark_llama_pipeline import cache_memory

    logits = torch.zeros(4, 8, dtype=torch.bfloat16)
    hidden = torch.zeros(2, 8)
    stage = SimpleNamespace(
        output_chunks=[logits, logits[:1], logits],
        fwd_cache={0: ((logits,), [hidden]), 1: ((logits[:2],), [hidden])},
    )
    assert cache_memory(stage) == {
        "output_chunks_len": 3,
        "output_chunks_storage_bytes": 64,
        "fwd_cache_len": 2,
        "fwd_cache_storage_bytes": 128,
    }
    assert logits.requires_grad is False


def test_empty_caches_are_observations_not_requirements():
    from tests.benchmarks.scripts.benchmark_llama_pipeline import cache_memory

    assert cache_memory(SimpleNamespace(output_chunks=[], fwd_cache={})) == {
        "output_chunks_len": 0,
        "output_chunks_storage_bytes": 0,
        "fwd_cache_len": 0,
        "fwd_cache_storage_bytes": 0,
    }


def test_final_fingerprints_match_exact_model_and_optimizer_state():
    from tests.benchmarks.scripts.benchmark_llama_pipeline import (
        final_state_fingerprints,
    )
    from tests.benchmarks.scripts.validate_llama_checkpoint import state_fingerprint

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    expected = {
        "model": state_fingerprint(model.state_dict()),
        "optimizer": state_fingerprint(optimizer.state_dict()),
    }
    assert final_state_fingerprints(model, optimizer) == expected
    with torch.no_grad():
        model.weight.add_(1)
    changed = final_state_fingerprints(model, optimizer)
    assert changed["model"] != expected["model"]
    assert changed["optimizer"] == expected["optimizer"]
    optimizer.state[model.weight]["exp_avg"].add_(1)
    assert (
        final_state_fingerprints(model, optimizer)["optimizer"] != expected["optimizer"]
    )


@pytest.mark.parametrize(
    "invalid", ["parameter_dtype", "optimizer_dtype", "model_nan", "optimizer_inf"]
)
def test_final_state_rejects_wrong_dtype_and_nonfinite(invalid):
    from tests.benchmarks.scripts.benchmark_llama_pipeline import (
        final_state_fingerprints,
    )

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    if invalid == "parameter_dtype":
        model.double()
    elif invalid == "optimizer_dtype":
        optimizer.state[model.weight]["exp_avg"] = optimizer.state[model.weight][
            "exp_avg"
        ].double()
    elif invalid == "model_nan":
        with torch.no_grad():
            model.weight.fill_(float("nan"))
    else:
        optimizer.state[model.weight]["exp_avg"].fill_(float("inf"))
    with pytest.raises(ValueError, match="FP32|nonfinite"):
        final_state_fingerprints(model, optimizer)


def script_arguments(name):
    if name == "validate_pipeline_precision":
        return ["--output", "out.json"]
    if name == "validate_llama_parallel":
        return ["--pp", "2", "--output", "out.json"]
    result = arguments()
    if name == "validate_llama_checkpoint":
        result[result.index("--data-file")] = "--data"
        result += ["--pp", "2", "--checkpoint-dir", "checkpoint"]
    return result


@pytest.mark.parametrize(
    "name",
    [
        "benchmark_llama_pipeline",
        "validate_llama_parallel",
        "validate_llama_checkpoint",
        "validate_pipeline_precision",
    ],
)
@pytest.mark.parametrize("selection", [None, "gpipe", "1f1b"])
def test_schedule_cli_defaults_and_passes_selection_to_config(
    monkeypatch, name, selection
):
    module = importlib.import_module(f"tests.benchmarks.scripts.{name}")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(
        torch.cuda, "set_device", lambda *a: pytest.fail("CUDA touched")
    )
    constructor = Mock(wraps=module.DistributedParallelConfig)
    monkeypatch.setattr(module, "DistributedParallelConfig", constructor)
    argv = script_arguments(name)
    if selection is not None:
        argv += ["--pipeline-schedule", selection]
    parsed = module.parse_args(argv)
    args = parsed[0] if isinstance(parsed, tuple) else parsed
    assert args.pipeline_schedule == (selection or "gpipe")
    assert constructor.call_args.kwargs["pipeline_schedule"] == args.pipeline_schedule
    if isinstance(parsed, tuple):
        assert parsed[1].pipeline_schedule == args.pipeline_schedule
        if name == "validate_pipeline_precision":
            assert (parsed[1].pp_size, parsed[1].microbatches) == (2, 2)


@pytest.mark.parametrize(
    "name",
    [
        "benchmark_llama_pipeline",
        "validate_llama_parallel",
        "validate_llama_checkpoint",
        "validate_pipeline_precision",
    ],
)
@pytest.mark.parametrize(
    "extra",
    [
        ["--pipeline-schedule", "interleaved"],
        ["--pipeline-schedule", "1f1b", "--pp", "1"],
        ["--pipeline-schedule", "1f1b", "--microbatches", "1"],
    ],
)
def test_schedule_cli_rejects_invalid_selection_before_cuda(monkeypatch, name, extra):
    module = importlib.import_module(f"tests.benchmarks.scripts.{name}")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(
        torch.cuda, "set_device", lambda *a: pytest.fail("CUDA touched")
    )
    with pytest.raises(SystemExit) as error:
        module.parse_args(script_arguments(name) + extra)
    assert error.value.code == 2


@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
def test_boundary_validator_supports_dp2_with_either_schedule(schedule):
    from tests.benchmarks.scripts.validate_pipeline_precision import parse_args

    args, config = parse_args(
        ["--dp", "2", "--pipeline-schedule", schedule, "--output", "out.json"]
    )
    assert args.pipeline_schedule == config.pipeline_schedule == schedule
    assert (config.dp_size, config.pp_size, config.microbatches, config.world_size) == (
        2,
        2,
        2,
        4,
    )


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
def test_llama_npu_validator_admits_fp32_layouts_without_device_init(
    layout, monkeypatch
):
    from tests.benchmarks.scripts import validate_llama_parallel as validator

    monkeypatch.setattr(torch.cuda, "set_device", Mock(side_effect=AssertionError))
    argv = ["--output", "out.json", "--accelerator", "npu"]
    for flag, size in zip(("--dp", "--tp", "--pp"), layout):
        argv += [flag, str(size)]
    args, config = validator.parse_args(argv)
    assert args.accelerator == "npu" and args.precision == "fp32"
    assert config.world_size == layout[0] * layout[1] * layout[2]


def test_llama_accelerator_defaults_to_cuda():
    from tests.benchmarks.scripts.validate_llama_parallel import parse_args

    assert parse_args(["--output", "out.json"])[0].accelerator == "cuda"


@pytest.mark.parametrize(
    "extra", [["--precision", "bf16"], ["--tp", "4"], ["--dp", "4", "--pp", "2"]]
)
def test_llama_npu_validator_rejects_unqualified_requests(extra, capsys):
    from tests.benchmarks.scripts.validate_llama_parallel import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--output", "out.json", "--accelerator", "npu"] + extra)
    assert "unrecognized arguments" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "version,extension,backend",
    [
        ("2.9.1", "2.7.1.post4", True),
        ("2.7.1", "2.7.1.post3", True),
        ("2.7.1", "2.7.1.post4", False),
    ],
)
def test_llama_npu_runtime_preflight_precedes_device_init(
    monkeypatch, version, extension, backend
):
    import sys

    from tests.benchmarks.scripts import validate_llama_parallel as validator

    npu = SimpleNamespace(set_device=Mock(side_effect=AssertionError("device touched")))
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(__version__=extension)
    )
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(validator.dist, "is_backend_available", lambda name: backend)
    args, _ = validator.parse_args(["--output", "out.json", "--accelerator", "npu"])
    with pytest.raises((ValueError, RuntimeError), match="2.7.1|HCCL"):
        validator.initialize_accelerator(args, 0)
    npu.set_device.assert_not_called()


@pytest.mark.parametrize("accelerator", ["cuda", "npu"])
def test_llama_accelerator_initialization_and_metadata(monkeypatch, accelerator):
    import sys

    from tests.benchmarks.scripts import validate_llama_parallel as validator

    api = SimpleNamespace(
        set_device=Mock(),
        get_device_properties=Mock(return_value=SimpleNamespace(uuid="real-cuda-uuid")),
    )
    monkeypatch.setattr(torch, accelerator, api, raising=False)
    monkeypatch.setattr(
        torch, "device", lambda kind, index: SimpleNamespace(type=kind, index=index)
    )
    monkeypatch.setattr(torch, "__version__", "2.7.1+local")
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(__version__="2.7.1.post4+local")
    )
    monkeypatch.setattr(
        validator.dist, "is_backend_available", lambda name: name == "hccl"
    )
    args, _ = validator.parse_args(
        ["--output", "out.json", "--accelerator", accelerator]
    )
    device, backend = validator.initialize_accelerator(args, 3)
    assert backend == ("hccl" if accelerator == "npu" else "nccl")
    api.set_device.assert_called_once_with(3)
    record = validator.accelerator_record(device)
    assert record["accelerator"] == accelerator and record["device_id"] == 3
    if accelerator == "cuda":
        assert record["gpu_uuid"] == "real-cuda-uuid"
    else:
        assert "gpu_uuid" not in record
        api.get_device_properties.assert_not_called()


@pytest.mark.parametrize(
    "accelerator,precision,enabled",
    [("cuda", "bf16", True), ("cuda", "fp32", False), ("npu", "fp32", False)],
)
def test_llama_reference_autocast_uses_selected_device(
    monkeypatch, accelerator, precision, enabled
):
    from tests.benchmarks.scripts import validate_llama_parallel as validator

    autocast = Mock()
    monkeypatch.setattr(torch, "autocast", autocast)
    validator.reference_autocast(
        SimpleNamespace(accelerator=accelerator, precision=precision)
    )
    autocast.assert_called_once_with(
        accelerator, dtype=torch.bfloat16, enabled=enabled, cache_enabled=False
    )


def test_llama_independent_reference_applies_exact_plan_entries(monkeypatch):
    from torch.distributed.tensor import parallel

    from tests.benchmarks.scripts import validate_llama_parallel as validator

    plan = validator.native_tensor_plan(2)
    leaves = {name: object() for name in plan}
    reference = SimpleNamespace(get_submodule=Mock(side_effect=leaves.__getitem__))
    apply = Mock()
    monkeypatch.setattr(parallel, "parallelize_module", apply)
    monkeypatch.setattr(validator, "native_tensor_plan", lambda layers: plan)
    mesh = object()
    validator.parallelize_reference(reference, mesh, 2)
    assert apply.call_count == len(plan)
    assert [call.args for call in apply.call_args_list] == [
        (leaves[name], mesh, style) for name, style in plan.items()
    ]


def test_llama_cuda_initialization_does_not_import_torch_npu(monkeypatch):
    import sys

    from tests.benchmarks.scripts import validate_llama_parallel as validator

    monkeypatch.setitem(sys.modules, "torch_npu", None)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    args, _ = validator.parse_args(["--output", "out.json"])
    device, backend = validator.initialize_accelerator(args, 0)
    assert device.type == "cuda" and backend == "nccl"


@pytest.mark.parametrize("accelerator", ["cuda", "npu"])
def test_llama_process_group_initialization_uses_backend_specific_kwargs(
    monkeypatch, accelerator
):
    import sys

    from tests.benchmarks.scripts import validate_llama_parallel as validator

    monkeypatch.setattr(
        sys, "argv", ["validate", "--output", "out.json", "--accelerator", accelerator]
    )
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    device = object()
    backend = "hccl" if accelerator == "npu" else "nccl"
    monkeypatch.setattr(
        validator, "initialize_accelerator", lambda *args: (device, backend)
    )
    initialize = Mock(side_effect=RuntimeError("stop before model compute"))
    monkeypatch.setattr(validator.dist, "init_process_group", initialize)
    with pytest.raises(RuntimeError, match="stop before model compute"):
        validator.main()
    assert initialize.call_args.args == (backend,)
    assert initialize.call_args.kwargs["timeout"].total_seconds() == 180
    if accelerator == "cuda":
        assert initialize.call_args.kwargs["device_id"] is device
    else:
        assert "device_id" not in initialize.call_args.kwargs

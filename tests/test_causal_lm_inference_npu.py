# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""CPU contract tests for NPU inference; not hardware qualification."""

import builtins
from types import SimpleNamespace

import pytest

from parascale.workloads.causal_lm_inference import CausalLmInferenceModel
from parascale.workloads.specs.causal_lm_inference import CausalLmInferenceSpec
from tests.test_causal_lm_workload import model_path as model_path


def spec(**options):
    return CausalLmInferenceSpec(model_path="model", input_path="prompts", **options)


@pytest.mark.parametrize(
    "device,status", [("cpu", "local_cpu"), ("cuda:0", "real_local"), ("npu:0", "real_local")]
)
def test_report_runtime_status_matches_resolved_device(monkeypatch, device, status):
    from parascale.runtime.inference import causal_lm

    closed = []
    model = SimpleNamespace(
        spec=spec(),
        resolve_device=lambda: (device, lambda: None),
        execution_metadata={"device": device},
        close=lambda: closed.append(True),
    )
    monkeypatch.setattr(
        causal_lm.InferenceRunner, "run", lambda self, batches, **kw: {"timing": {}}
    )
    result = causal_lm.run_causal_lm_inference(model, [])
    assert result["runtime_status"] == status
    assert closed == [True]


@pytest.mark.parametrize("device", ["npu", "npu:0", "npu:3"])
@pytest.mark.parametrize("execution", ["float", "reference", "npu_int8"])
def test_npu_spec_accepts_dynamic_execution(device, execution):
    value = spec(
        device=device,
        execution=execution,
        artifact_path=None if execution == "float" else "weights.pt",
    )
    assert value.device == device
    assert value.cache_implementation == "dynamic"


@pytest.mark.parametrize(
    "options,match",
    [
        ({"execution": "gemlite_int8", "artifact_path": "a"}, "CUDA"),
        ({"cache_implementation": "static"}, "NPU.*static|static.*NPU"),
        ({"compile_mode": "max-autotune"}, "NPU.*compil|compil.*NPU"),
        ({"attention_policy": "math"}, "NPU.*attention|attention.*NPU"),
        ({"execution": "npu_int8", "artifact_path": "a", "precision": "fp32"}, "BF16"),
        ({"execution": "npu_int8", "artifact_path": "a", "precision": "fp16"}, "BF16"),
    ],
)
def test_npu_rejects_unqualified_policies(options, match):
    with pytest.raises(ValueError, match=match):
        spec(device="npu:0", **options)


@pytest.mark.parametrize("device,precision", [("cpu", "fp32"), ("cuda:0", "bf16")])
def test_npu_backend_requires_npu(device, precision):
    with pytest.raises(ValueError, match="npu_int8 requires NPU"):
        spec(
            device=device, precision=precision, execution="npu_int8", artifact_path="a"
        )


def test_npu_config_defaults_and_device_agreement():
    config = {
        "model": {"pretrained_model_name_or_path": "model"},
        "data": {"type": "prompts_jsonl", "path": "prompts"},
        "runtime": {"accelerator": "npu"},
    }
    assert CausalLmInferenceSpec.from_config(config).device == "npu:0"
    config["runtime"]["device"] = "cuda:0"
    with pytest.raises(ValueError, match="disagree"):
        CausalLmInferenceSpec.from_config(config)


@pytest.mark.parametrize("requested,index", [("npu", 0), ("npu:2", 2)])
def test_npu_lazy_registration_before_device_and_real_module(
    monkeypatch, requested, index
):
    torch = pytest.importorskip("torch")
    events = []
    module = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 3,
        set_device=lambda value: events.append(("select", value)),
    )
    original_import = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "torch_npu":
            events.append("import")
            monkeypatch.setattr(torch, "npu", module, raising=False)
            return SimpleNamespace()
        return original_import(name, *args, **kwargs)

    def device(value):
        assert events == ["import"]
        assert value == requested
        events.append("device")
        return SimpleNamespace(type="npu", index=None if requested == "npu" else index)

    monkeypatch.setattr(builtins, "__import__", importing)
    monkeypatch.setattr(torch, "device", device)
    resolved, getter = CausalLmInferenceModel(spec(device=requested)).resolve_device()
    assert resolved == f"npu:{index}"
    assert getter() is module
    assert events == ["import", "device", ("select", index)]
    from parascale.runtime.training.memory import RuntimeMemoryTracker

    module.synchronize = lambda: events.append("sync")
    module.reset_peak_memory_stats = lambda: events.append("reset")
    module.max_memory_allocated = lambda: 512
    module.memory_allocated = lambda: 256
    tracker = RuntimeMemoryTracker(accelerator_getter=getter)
    tracker.synchronize_device()
    tracker.reset_peak_memory_stats()
    metrics = {}
    tracker.add_peak_memory_metrics(metrics)
    assert events[-2:] == ["sync", "reset"]
    assert metrics == {"peak_memory_bytes": 512, "allocated_memory_bytes": 256}


@pytest.mark.parametrize("failure", ["import", "module", "unavailable", "index"])
def test_npu_resolution_fails_explicitly(monkeypatch, failure):
    torch = pytest.importorskip("torch")
    original_import = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "torch_npu":
            if failure == "import":
                raise ImportError("missing extension")
            return SimpleNamespace()
        return original_import(name, *args, **kwargs)

    module = (
        None
        if failure == "module"
        else SimpleNamespace(
            is_available=lambda: failure != "unavailable",
            device_count=lambda: 1,
            set_device=lambda value: pytest.fail("must not select unavailable NPU"),
        )
    )
    monkeypatch.setattr(builtins, "__import__", importing)
    monkeypatch.setattr(torch, "npu", module, raising=False)
    monkeypatch.setattr(
        torch, "device", lambda value: SimpleNamespace(type="npu", index=2)
    )
    with pytest.raises(RuntimeError, match="NPU|torch_npu"):
        CausalLmInferenceModel(spec(device="npu:2")).resolve_device()


def test_cpu_resolution_never_imports_npu(monkeypatch):
    pytest.importorskip("torch")
    original_import = builtins.__import__

    def importing(name, *args, **kwargs):
        assert name != "torch_npu"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    device, getter = CausalLmInferenceModel(
        spec(device="cpu", precision="fp32")
    ).resolve_device()
    assert device == "cpu" and getter() is None


def test_npu_auto_generation_never_calls_cuda_policy(monkeypatch):
    torch = pytest.importorskip("torch")
    import parascale.workloads.causal_lm_inference as workload

    adapter = CausalLmInferenceModel(spec(device="npu:0"))
    adapter._model = SimpleNamespace(model=object())
    adapter._tokenizer = SimpleNamespace(
        pad_token_id=0, decode=lambda ids, **kw: str(ids)
    )
    adapter._eos_ids = {1}
    adapter._execution = {"generation_config": None}

    def generate(*args, **kwargs):
        assert kwargs["static_cache"] is False
        assert kwargs["compile_static"] is False
        kwargs["logits_processor"][0](args[1], torch.zeros(1, 7))
        return torch.tensor([[3, 4, 5, 1]])

    monkeypatch.setattr(workload, "generate_causal_tokens", generate)
    monkeypatch.setattr(
        workload, "attention_policy", lambda policy: pytest.fail("CUDA policy")
    )
    result = adapter.generate(
        {
            "input_ids": torch.tensor([[3, 4]]),
            "attention_mask": torch.ones(1, 2),
            "prompt_lengths": [2],
            "ids": ["one"],
        }
    )
    assert result["counts"] == {
        "requests": 1,
        "prompt_tokens": 2,
        "generated_tokens": 2,
    }
    assert adapter.execution_metadata["attention_policy"] == {
        "requested": "auto",
        "enabled": None,
        "device_type": "npu",
        "controlled": False,
    }


def test_npu_fusion_passes_explicit_backend(model_path, tmp_path, monkeypatch):
    import torch

    import parascale.quantization as quantization
    from parascale.workloads.causal_lm_inference import (
        build_causal_lm_inference_components,
    )
    from tests.test_causal_lm_inference import infer_config

    artifact = tmp_path / "artifact.pt"
    artifact.write_bytes(b"contract-only artifact")
    config = infer_config(
        model_path,
        tmp_path,
        precision="bf16",
        execution="npu_int8",
        artifact_path=str(artifact),
    )
    config["runtime"]["device"] = "npu:0"
    monkeypatch.setattr(
        CausalLmInferenceModel, "resolve_device", lambda self: ("cpu", lambda: None)
    )
    monkeypatch.setattr(
        quantization,
        "load_quantized_model",
        lambda path, model: (model, SimpleNamespace(to_dict=lambda: {}), None),
    )
    calls = []

    def prepare(model, *, inplace=False, backend="gemlite_int8"):
        assert not model.training
        assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
        calls.append((inplace, backend))
        return model, {"backend": backend}

    monkeypatch.setattr(quantization, "prepare_quantized_inference_model", prepare)
    adapter, _, _ = build_causal_lm_inference_components(config)
    try:
        adapter.eval()
        adapter.eval()
        assert calls == [(True, "npu_int8")]
        assert adapter.execution_metadata["fusion"] == {"backend": "npu_int8"}
    finally:
        adapter.close()


def test_npu_contract_public_generation_reload_and_dynamic_isolation(
    model_path, tmp_path, monkeypatch
):
    from parascale.commands.run import run_inference_from_config
    from tests.test_causal_lm_inference import infer_config

    config = infer_config(model_path, tmp_path)
    config["runtime"].update(accelerator="npu", device="npu:0")
    # Exercise real local HF generation; CPU substitution is not NPU evidence.
    monkeypatch.setattr(
        CausalLmInferenceModel, "resolve_device", lambda self: ("cpu", lambda: None)
    )
    closed = []
    original_close = CausalLmInferenceModel.close

    def close(adapter):
        original_close(adapter)
        closed.append(adapter)

    monkeypatch.setattr(CausalLmInferenceModel, "close", close)
    first = run_inference_from_config(config)
    second = run_inference_from_config(config)
    assert first["outputs"] == second["outputs"]
    assert first["metrics"]["requests"] == 3
    assert first["metrics"]["prompt_tokens"] == 8
    records = [row for batch in first["outputs"] for row in batch["records"]]
    assert first["metrics"]["generated_tokens"] == sum(
        row["generated_tokens"] for row in records
    )
    config["inference"].update(batch_size=1, warmup_steps=0)
    isolated = run_inference_from_config(config)
    assert records == [row for batch in isolated["outputs"] for row in batch["records"]]
    assert len(closed) == 3
    for adapter in closed:
        assert adapter._model is None and adapter._tokenizer is None
        with pytest.raises(RuntimeError, match="closed"):
            adapter.eval()

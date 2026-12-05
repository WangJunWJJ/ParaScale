# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Real NPU generation must reject invalid logits before publishing output."""

import pytest

from parascale.runtime.inference.causal_lm import run_causal_lm_inference
from parascale.workloads.causal_lm_inference import build_causal_lm_inference_components
from tests.test_causal_lm_inference import infer_config
from tests.test_causal_lm_workload import model_path as model_path
from tests.test_quantization_npu import npu_torch as npu_torch


@pytest.mark.parametrize("bad_step", [1, 2])
@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), -float("inf")])
def test_npu_generation_health_public_output(npu_torch, model_path, tmp_path, bad_step, invalid):
    torch = npu_torch
    output_path = tmp_path / "generated.jsonl"
    config = infer_config(model_path, tmp_path, precision="bf16", warmup_steps=0,
                          batch_size=1, output_jsonl=str(output_path))
    config["runtime"]["device"] = "npu:0"
    adapter, batches, _ = build_causal_lm_inference_components(config)
    adapter.eval()
    calls = []

    def inject(module, args, output):
        assert output.device.type == "npu"
        calls.append(True)
        result = output.clone()
        result[..., 0] = 1000.0
        if invalid is not None and len(calls) == bad_step:
            result[..., 2] = invalid
        return result

    handle = adapter._model.model.lm_head.register_forward_hook(inject)
    try:
        if invalid is None:
            result = run_causal_lm_inference(adapter, batches)
            assert result["device"] == "npu:0" and result["metrics"]["requests"] == 3
            assert result["metrics"]["generated_tokens"] == 9
            assert output_path.is_file()
        else:
            with pytest.raises(FloatingPointError, match="nonfinite.*logits"):
                run_causal_lm_inference(adapter, batches)
            assert not output_path.exists()
            assert output_path.with_suffix(".jsonl.partial").read_text(encoding="utf-8") == ""
            assert len(calls) == 3
    finally:
        handle.remove()
        torch.npu.synchronize()
        adapter.close()
    assert adapter._closed and adapter._model is None


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), -float("inf")])
def test_npu_generation_health_extremes(npu_torch, dtype_name, invalid):
    from parascale.runtime.inference.generation_health import GenerationHealth

    torch = npu_torch
    dtype = getattr(torch, dtype_name)
    maximum = torch.finfo(dtype).max
    scores = torch.tensor([[maximum, -maximum], [0.0, maximum]], device="npu", dtype=dtype).t()
    guard = GenerationHealth()
    assert guard(None, scores) is scores
    if invalid is not None:
        changed = scores.clone()
        changed[0, 1] = invalid
        guard(None, changed)
    guard(None, scores)
    if invalid is None:
        guard.finish()
    else:
        with pytest.raises(FloatingPointError, match="nonfinite"):
            guard.finish()

# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Product-only deferred rejection of nonfinite raw generation logits."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from parascale.runtime.inference.causal_lm import run_causal_lm_inference  # noqa: E402
from parascale.runtime.inference.generation import generate_causal_tokens  # noqa: E402
from parascale.workloads.causal_lm_inference import (  # noqa: E402
    build_causal_lm_inference_components,
    generation_output,
)
from tests.test_causal_lm_inference import infer_config  # noqa: E402
from tests.test_causal_lm_workload import model_path as model_path  # noqa: E402


@pytest.mark.parametrize("value", [0.125, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("bad_step", [1, 2])
def test_real_hf_product_rejects_nonfinite_raw_logits(model_path, tmp_path, value, bad_step):
    config = infer_config(model_path, tmp_path, warmup_steps=0, batch_size=1)
    adapter, _, _ = build_causal_lm_inference_components(config)
    adapter.eval()
    calls = []

    def inject(module, args, output):
        calls.append(True)
        output = output.clone()
        output[..., 0] = 1000.0  # Keep EOS out of early steps.
        if len(calls) == bad_step:
            output[..., 2] = value
        return output

    handle = adapter._model.model.lm_head.register_forward_hook(inject)
    batch = adapter.prepare_batch({"prompts": ["a b"], "ids": ["one"]})
    try:
        if value == 0.125:
            result = adapter.generate(batch)
            assert result["records"][0]["generated_token_ids"] == [0, 0, 0]
        else:
            with pytest.raises(FloatingPointError, match="nonfinite.*logits"):
                adapter.generate(batch)
        assert len(calls) == 3  # Detection is deferred until generate returns.
    finally:
        handle.remove()
        adapter.close()


def test_actual_processor_order_and_normal_outputs_are_unchanged(model_path, tmp_path, monkeypatch):
    from transformers import MinLengthLogitsProcessor

    from parascale.runtime.inference.generation_health import GenerationHealth

    config = infer_config(model_path, tmp_path, warmup_steps=0)
    adapter, _, _ = build_causal_lm_inference_components(config)
    adapter.eval()
    model = adapter._model.model
    model.generation_config.min_length = 30
    model.generation_config.min_new_tokens = 20
    model.generation_config.suppress_tokens = [0, 2]
    model.generation_config.forced_eos_token_id = 1
    original = model._get_logits_processor
    chains = []
    raw_logits = []
    checked = []
    original_check = GenerationHealth.__call__

    def observe_logits(module, args, output):
        raw_logits.append(output[:, -1].detach().float().clone())

    def check_raw(self, input_ids, scores):
        torch.testing.assert_close(scores, raw_logits[-1], rtol=0, atol=0)
        checked.append(True)
        return original_check(self, input_ids, scores)

    def observe_chain(*args, **kwargs):
        chain = original(*args, **kwargs)
        chains.append(list(chain))
        return chain

    monkeypatch.setattr(model, "_get_logits_processor", observe_chain)
    monkeypatch.setattr(GenerationHealth, "__call__", check_raw)
    handle = model.lm_head.register_forward_hook(observe_logits)
    batch = adapter.prepare_batch({"prompts": ["a b", "c d"], "ids": ["one", "two"]})
    try:
        with torch.inference_mode():
            tokens = generate_causal_tokens(
                model, batch["input_ids"], batch["attention_mask"], 3, 0, eos_token_id=[1],
            )
        expected = generation_output(
            tokens.tolist(), input_width=batch["input_ids"].shape[1],
            prompt_lengths=batch["prompt_lengths"], ids=batch["ids"],
            tokenizer=adapter._tokenizer, eos_ids={1},
        )
        assert adapter.generate(batch) == expected
        assert adapter.generate(batch) == expected
        assert checked
        for prefix in (chains[0], chains[1][:-1], chains[2][:-1]):
            assert all(type(processor) is MinLengthLogitsProcessor for processor in prefix)
            assert all(processor.min_length == batch["input_ids"].shape[1] for processor in prefix)
        assert type(chains[1][-1]) is type(chains[2][-1]) is GenerationHealth
        assert chains[1][-1] is not chains[2][-1]
        assert adapter.execution_metadata["generation_config"]["min_length"] == 0
    finally:
        handle.remove()
        adapter.close()


def test_zero_processor_calls_rejects_bypass(model_path, tmp_path, monkeypatch):
    import parascale.workloads.causal_lm_inference as workload

    adapter, _, _ = build_causal_lm_inference_components(infer_config(model_path, tmp_path))
    batch = adapter.prepare_batch({"prompts": ["a"], "ids": ["one"]})
    monkeypatch.setattr(workload, "generate_causal_tokens", lambda *a, **kw: batch["input_ids"])
    try:
        with pytest.raises(RuntimeError, match="no logits"):
            adapter.generate(batch)
    finally:
        adapter.close()


@pytest.mark.parametrize("warmup_steps,bad_call", [(0, 1), (0, 4), (1, 1)])
def test_invalid_batch_never_publishes_final_output_and_closes(
    model_path, tmp_path, warmup_steps, bad_call,
):
    output_path = tmp_path / "records.jsonl"
    config = infer_config(model_path, tmp_path, warmup_steps=warmup_steps, batch_size=1,
                          output_jsonl=str(output_path))
    adapter, batches, _ = build_causal_lm_inference_components(config)
    adapter.eval()
    calls = []

    def inject(module, args, output):
        calls.append(True)
        output = output.clone()
        output[..., 0] = 1000.0
        if len(calls) == bad_call:
            output[..., 2] = float("nan")
        return output

    handle = adapter._model.model.lm_head.register_forward_hook(inject)
    try:
        with pytest.raises(FloatingPointError, match="nonfinite.*logits"):
            run_causal_lm_inference(adapter, batches)
    finally:
        handle.remove()
    assert not output_path.exists()
    rows = [json.loads(row) for row in output_path.with_suffix(".jsonl.partial").read_text(
        encoding="utf-8"
    ).splitlines()]
    assert [row["id"] for row in rows] == ([] if bad_call == 1 else ["one"])
    assert adapter._closed and adapter._model is None and adapter._tokenizer is None


@pytest.mark.parametrize("invalid", [False, True])
def test_guard_reads_host_only_once_at_finish_and_does_not_mutate_scores(invalid):
    from torch.utils._python_dispatch import TorchDispatchMode

    from parascale.runtime.inference.generation_health import GenerationHealth

    class Reads(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if "_local_scalar_dense" in str(func):
                self.count += 1
            return func(*args, **(kwargs or {}))

    guard = GenerationHealth()
    inputs = torch.ones(2, 3, dtype=torch.long)
    scores = torch.ones(2, 7)
    bad = scores.clone()
    if invalid:
        bad[0, 6] = float("nan")
    with Reads() as reads:
        for value in (scores, bad, scores):
            assert guard(inputs, value) is value
        assert reads.count == 0
        if invalid:
            with pytest.raises(FloatingPointError, match="nonfinite.*logits"):
                guard.finish()
        else:
            guard.finish()
        assert reads.count == 1
    torch.testing.assert_close(scores, torch.ones_like(scores), rtol=0, atol=0)


def test_zero_call_guard_needs_no_host_read(monkeypatch):
    from parascale.runtime.inference.generation_health import GenerationHealth

    monkeypatch.setattr(torch.Tensor, "item", lambda self: pytest.fail("unexpected host read"))
    with pytest.raises(RuntimeError, match="no logits"):
        GenerationHealth().finish()


def test_guard_reduces_each_step_before_checking_finiteness(monkeypatch):
    from parascale.runtime.inference.generation_health import GenerationHealth

    original = torch.isfinite
    checked_shapes = []

    def record(value):
        checked_shapes.append(tuple(value.shape))
        return original(value)

    guard = GenerationHealth()
    monkeypatch.setattr(torch, "isfinite", record)
    for _ in range(3):
        guard(None, torch.ones(4, 32))
    assert checked_shapes == []
    guard.finish()
    assert checked_shapes == [()]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -float("inf")])
def test_guard_extreme_values_do_not_overflow_or_clear_invalid_history(dtype, bad):
    from parascale.runtime.inference.generation_health import GenerationHealth

    guard = GenerationHealth()
    maximum = torch.finfo(dtype).max
    scores = torch.tensor([[maximum, -maximum], [0.0, maximum]], dtype=dtype).t()
    assert not scores.is_contiguous()
    guard(None, scores)
    if bad is not None:
        invalid = scores.clone()
        invalid[0, 1] = bad
        guard(None, invalid)
    guard(None, scores)
    if bad is None:
        guard.finish()
    else:
        with pytest.raises(FloatingPointError, match="nonfinite"):
            guard.finish()

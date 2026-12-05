# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Early output validation must still release a preloaded inference model."""

from types import SimpleNamespace

import pytest

from parascale.runtime.inference.causal_lm import run_causal_lm_inference
from parascale.workloads.causal_lm_inference import CausalLmInferenceModel


@pytest.mark.parametrize("conflict", ["output_exists", "partial_exists", "input_overlap", "model_overlap"])
def test_output_path_failure_closes_preloaded_model(tmp_path, monkeypatch, conflict):
    model_root = tmp_path / "model"
    model_root.mkdir()
    input_path = tmp_path / "input.jsonl"
    input_path.write_text("input asset", encoding="utf-8")
    output = tmp_path / "output.jsonl"
    protected = input_path
    expected_error = ValueError
    if conflict in {"output_exists", "partial_exists"}:
        protected = output if conflict == "output_exists" else output.with_suffix(".jsonl.partial")
        protected.write_text("existing output", encoding="utf-8")
        expected_error = FileExistsError
    elif conflict == "input_overlap":
        output = input_path
    else:
        output = model_root / "output.jsonl"
    before = protected.read_bytes()
    model = CausalLmInferenceModel(SimpleNamespace(
        model_path=str(model_root), input_path=str(input_path),
        artifact_path=None, output_jsonl=str(output),
    ))
    model._model, model._tokenizer = object(), object()
    closed = []
    original_close = model.close

    def close():
        closed.append(True)
        original_close()

    monkeypatch.setattr(model, "close", close)
    monkeypatch.setattr(model, "resolve_device", lambda: pytest.fail("resolved device before validation"))
    with pytest.raises(expected_error):
        run_causal_lm_inference(model, [])
    assert closed == [True]
    assert model._closed and model._model is None and model._tokenizer is None
    assert protected.read_bytes() == before

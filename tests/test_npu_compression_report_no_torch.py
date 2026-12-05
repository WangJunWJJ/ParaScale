# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Executable harness payload examples; synthetic fixtures are not NPU evidence."""

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).parent / "benchmarks/tools/npu_compression_report.py"


@pytest.fixture
def report():
    assert SOURCE.exists(), "NPU acceptance evaluator has not been implemented"
    spec = importlib.util.spec_from_file_location("npu_report", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def example_payload(kind="ptq"):
    """Return a JSON-serializable example for evaluate_compression(**payload).

    Evidence flags below illustrate the required *real harness* attestations.
    This fixture itself never constitutes actual-device evidence.
    """
    metadata = dict(source="TinyLlama@59f6f375b26bde864a6ca194a9a3044570490064",
                    tokenizer="tokenizer-sha256", split="final-v1", device="npu:0/910B4",
                    precision="bf16-activations", attention="math", cache="dynamic",
                    batch=2, prompt="prompt-manifest-sha256",
                    timing_policy="warm-synchronized-e2e-generated-tokens")
    evidence = dict(actual_device=True, no_mock=True, functional=True,
                    serialization=True, fresh_process_reload=True,
                    artifact="artifact-sha256", export_process="export-uuid",
                    reload_process="reload-uuid", uncontended=True)
    baseline = dict(metadata=metadata, ppl=10.0, weight_format="bf16", evidence=evidence)
    candidate = copy.deepcopy(baseline)
    candidate.update(ppl=10.2, weight_format="int8" if kind in ("ptq", "qat") else "bf16")
    candidate["evidence"]["artifact"] = "candidate-sha256"
    candidate["evidence"]["native_dispatch"] = dict(
        operator="npu_weight_quant_batchmatmul", device="NPU", count=12,
        device_time_us=100.0, trace="trace-sha256", annotation=False,
        floating_weight_fallback=False)
    requests = [dict(id="prompt-0", max_new_tokens=32), dict(id="prompt-1", max_new_tokens=32)]
    pairs = []
    for order in ("AB", "BA", "AB"):
        run = dict(metadata=copy.deepcopy(metadata), mode="natural_eos",
                   requests=copy.deepcopy(requests), actual_tokens=[20, 20],
                   stop_reasons=["eos", "eos"], elapsed_seconds=4.0)
        faster = copy.deepcopy(run)
        faster.update(actual_tokens=[18, 18], elapsed_seconds=3.0)
        pairs.append(dict(order=order, baseline=run, candidate=faster))
    splits = {role: dict(identity=identity, sample_ids=[role + "-sample"])
              for role, identity in (("train", "train-v1"), ("calibration", "cal-v1"),
                                     ("tuning", "tune-v1"), ("final_test", "final-v1"))}
    data = dict(splits=splits, no_test_leakage=True, final_test_frozen=True)
    payload = dict(kind=kind, baseline=baseline, candidate=candidate, pairs=pairs, data=data)
    if kind == "distillation":
        ce = copy.deepcopy(candidate)
        ce["ppl"] = 10.5
        ce["evidence"]["artifact"] = "ce-sha256"
        training = dict(initial_artifact="compact-init-sha256", token_budget=1000,
                        consumed_tokens=1000, train_split="train-v1",
                        optimizer_config_sha256="optimizer-config-sha256",
                        lr_schedule_sha256="lr-schedule-sha256", seed=0,
                        data_order_sha256="data-order-sha256",
                        student_architecture="compact-config-sha256", objective="ce_only")
        payload["distillation"] = dict(ce=ce, ce_training=training,
                                      kd_training=copy.deepcopy(training))
        payload["distillation"]["kd_training"]["objective"] = "ce_plus_kd"
    return payload


@pytest.mark.parametrize("kind", ["ptq", "qat", "pruning", "distillation"])
def test_joint_acceptance_and_natural_eos_counts(report, kind):
    payload = example_payload(kind)
    result = report.evaluate_compression(**json.loads(json.dumps(payload)))
    assert result["accepted"], result
    assert result["violations"] == []
    assert result["throughput"]["median"] == pytest.approx(1.2)
    assert result["throughput"]["range"] == pytest.approx([1.2, 1.2])
    if kind == "distillation":
        assert result["distillation"]["ppl_improvement"] == pytest.approx(0.3)
        assert result["distillation"]["quality_improved"] is True


@pytest.mark.parametrize("path,value,reason", [
    (("candidate", "ppl"), 10.31, "ppl"),
    (("candidate", "ppl"), float("nan"), "ppl"),
    (("baseline", "ppl"), 0, "ppl"),
    (("candidate", "ppl"), True, "ppl"),
    (("baseline", "weight_format"), "fp32", "bf16"),
    (("data", "no_test_leakage"), False, "no_test_leakage"),
    (("data", "final_test_frozen"), False, "final_test_frozen"),
    (("data", "splits", "train", "identity"), "final-v1", "disjoint"),
    (("data", "splits", "train", "sample_ids"), ["final_test-sample"], "disjoint"),
    (("candidate", "evidence", "actual_device"), False, "actual_device"),
    (("candidate", "evidence", "no_mock"), "true", "no_mock"),
    (("candidate", "evidence", "fresh_process_reload"), False, "fresh_process_reload"),
    (("candidate", "evidence", "reload_process"), "export-uuid", "process"),
    (("candidate", "evidence", "native_dispatch", "device"), "CPU", "native_dispatch"),
    (("candidate", "evidence", "native_dispatch", "floating_weight_fallback"), True, "native_dispatch"),
    (("candidate", "evidence", "native_dispatch", "count"), 0, "native_dispatch"),
    (("pairs", 0, "candidate", "mode"), "forced_tokens", "natural_eos"),
    (("pairs", 1, "order"), "AB", "alternating"),
    (("pairs", 0, "candidate", "elapsed_seconds"), float("inf"), "elapsed_seconds"),
    (("pairs", 0, "candidate", "actual_tokens"), [33, 18], "actual_tokens"),
    (("pairs", 0, "candidate", "actual_tokens"), [0, 18], "actual_tokens"),
    (("pairs", 0, "candidate", "requests", 0, "max_new_tokens"), 64, "requests"),
    (("pairs", 0, "candidate", "stop_reasons"), ["length", "eos"], "stop_reasons"),
])
def test_rejects_invalid_evidence(report, path, value, reason):
    payload = example_payload()
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    result = report.evaluate_compression(**payload)
    assert not result["accepted"]
    assert any(reason in error for error in result["violations"]), result


@pytest.mark.parametrize("field", ["source", "tokenizer", "split", "device", "precision",
                                  "attention", "cache", "batch", "prompt", "timing_policy"])
@pytest.mark.parametrize("where", ["candidate", "pair"])
def test_exact_metadata_matching(report, field, where):
    payload = example_payload()
    target = payload["candidate"] if where == "candidate" else payload["pairs"][1]["candidate"]
    target["metadata"][field] = "different"
    result = report.evaluate_compression(**payload)
    assert not result["accepted"]
    assert any(field in error for error in result["violations"])


def test_pair_count_median_and_every_pair_gate(report):
    payload = example_payload()
    payload["pairs"].pop()
    assert not report.evaluate_compression(**payload)["accepted"]
    payload = example_payload()
    payload["pairs"][0]["candidate"]["elapsed_seconds"] = 3.6
    result = report.evaluate_compression(**payload)
    assert not result["accepted"]
    assert any("every pair" in error for error in result["violations"])
    for pair in payload["pairs"]:
        pair["candidate"]["elapsed_seconds"] = 3.5
    assert not report.evaluate_compression(**payload)["accepted"]


@pytest.mark.parametrize("kind,limit", [("ptq", 10.3), ("qat", 10.3), ("pruning", 11.0)])
def test_quality_boundary(report, kind, limit):
    payload = example_payload(kind)
    payload["candidate"]["ppl"] = limit
    assert report.evaluate_compression(**payload)["accepted"]
    payload["candidate"]["ppl"] += 0.001
    assert not report.evaluate_compression(**payload)["accepted"]


@pytest.mark.parametrize("field,value", [("initial_artifact", "other"), ("token_budget", 999),
                                       ("consumed_tokens", 999), ("train_split", "final-v1"),
                                       ("student_architecture", "other"), ("objective", "ce_plus_kd")])
def test_distillation_requires_matched_ce_control(report, field, value):
    payload = example_payload("distillation")
    payload["distillation"]["ce_training"][field] = value
    assert not report.evaluate_compression(**payload)["accepted"]


@pytest.mark.parametrize("field", ["optimizer_config_sha256", "lr_schedule_sha256",
                                  "seed", "data_order_sha256"])
@pytest.mark.parametrize("change", ["mismatch", "missing_ce", "missing_kd", "missing_both"])
def test_distillation_training_controls_required_and_matched(report, field, change):
    payload = example_payload("distillation")
    control = payload["distillation"]
    if change == "mismatch":
        control["kd_training"][field] = 1 if field == "seed" else "different-sha256"
    else:
        for side in ("ce", "kd"):
            if change in ("missing_" + side, "missing_both"):
                del control[side + "_training"][field]
    result = report.evaluate_compression(**payload)
    assert not result["accepted"]
    assert any(f"distillation.{field}:" in error for error in result["violations"])


@pytest.mark.parametrize("seed", [-1, True, False, 0.0, "0", None])
def test_distillation_rejects_matching_invalid_seeds(report, seed):
    payload = example_payload("distillation")
    for side in ("ce_training", "kd_training"):
        payload["distillation"][side]["seed"] = seed
    assert not report.evaluate_compression(**payload)["accepted"]


@pytest.mark.parametrize("field", ["optimizer_config_sha256", "lr_schedule_sha256",
                                  "data_order_sha256"])
@pytest.mark.parametrize("value", ["", "   ", None, 123])
def test_distillation_rejects_matching_empty_or_invalid_controls(report, field, value):
    payload = example_payload("distillation")
    for side in ("ce_training", "kd_training"):
        payload["distillation"][side][field] = value
    assert not report.evaluate_compression(**payload)["accepted"]


@pytest.mark.parametrize("seed", [0, 42])
def test_distillation_accepts_matching_nonnegative_integer_seed(report, seed):
    payload = example_payload("distillation")
    for side in ("ce_training", "kd_training"):
        payload["distillation"][side]["seed"] = seed
    assert report.evaluate_compression(**payload)["accepted"]


def test_quantized_evidence_cannot_be_missing(report):
    payload = example_payload()
    del payload["candidate"]["evidence"]["native_dispatch"]
    assert not report.evaluate_compression(**payload)["accepted"]


@pytest.mark.parametrize("field", ["source", "tokenizer", "split", "device", "precision",
                                  "attention", "cache", "batch", "prompt", "timing_policy"])
def test_missing_shared_metadata_is_not_a_match(report, field):
    payload = example_payload()
    del payload["baseline"]["metadata"][field]
    del payload["candidate"]["metadata"][field]
    assert not report.evaluate_compression(**payload)["accepted"]


def test_alternation_can_start_with_candidate(report):
    payload = example_payload()
    for pair, order in zip(payload["pairs"], ("BA", "AB", "BA")):
        pair["order"] = order
    assert report.evaluate_compression(**payload)["accepted"]


def test_invalid_quality_ratio_is_json_serializable(report):
    payload = example_payload()
    payload["baseline"]["ppl"] = 1e-300
    payload["candidate"]["ppl"] = 1e300
    result = report.evaluate_compression(**payload)
    assert not result["accepted"]
    json.dumps(result, allow_nan=False)


def test_distillation_benefit_is_not_speedup_or_mandatory(report):
    payload = example_payload("distillation")
    payload["distillation"]["ce"]["ppl"] = 10.1
    result = report.evaluate_compression(**payload)
    assert result["accepted"]
    assert result["distillation"]["quality_improved"] is False
    assert result["distillation"]["ppl_improvement"] == pytest.approx(-0.1)
    del payload["distillation"]
    assert not report.evaluate_compression(**payload)["accepted"]


@pytest.mark.parametrize("field", ["baseline", "candidate", "pairs", "data"])
@pytest.mark.parametrize("value", [None, {}, [], "bad"])
def test_malformed_sections_return_violations(report, field, value):
    payload = example_payload()
    payload[field] = value
    result = report.evaluate_compression(**payload)
    assert not result["accepted"] and result["violations"]


def test_import_and_evaluation_without_torch(report):
    code = '''import importlib.abc, runpy, sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'torch_npu', 'parascale'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockTorch())
module = runpy.run_path(sys.argv[1])
assert module['evaluate_compression']()['accepted'] is False
'''
    subprocess.run([sys.executable, "-I", "-c", code, str(SOURCE)], check=True)

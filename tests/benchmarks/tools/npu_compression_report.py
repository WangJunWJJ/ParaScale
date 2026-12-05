# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""CPU-only NPU report gates, not a runtime or a verifier of trace authenticity.

Harness entry point: ``evaluate_compression(**payload)``. Executable payloads
live in ``tests/test_npu_compression_report_no_torch.py::example_payload``.
Each payload describes ONE workload/candidate, not completion of the full goal.
Parents must retain all cases, including failures, across PTQ/QAT/pruning/KD.

Metadata describes the shared original source revision and activation precision
policy; candidate weight storage is recorded separately. Split sample_ids must
be canonical corpus/window identities, not independently renamed row numbers.
Evidence is an attestation bound to the measured artifact; the harness must
retain its real logs/traces. CPU fixtures cannot establish device performance.
Startup is excluded from warm timing. Forced-token diagnostics belong outside
the acceptance pairs. No torch imports, device access, or file I/O occurs here.
"""

import math
from statistics import median
from typing import Any

METADATA_FIELDS = ("source", "tokenizer", "split", "device", "precision", "attention",
                   "cache", "batch", "prompt", "timing_policy")
TIMING_POLICY = "warm-synchronized-e2e-generated-tokens"


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _positive(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def _integer(value: Any) -> bool:
    return type(value) is int and value > 0


def _metadata(actual: Any, expected: Any, label: str) -> list[str]:
    actual, expected = _mapping(actual), _mapping(expected)
    errors = []
    for field in METADATA_FIELDS:
        value = actual.get(field)
        valid = _integer(value) if field == "batch" else _text(value)
        if not valid or type(value) is not type(expected.get(field)) or value != expected.get(field):
            errors.append(f"{label}.metadata.{field}: missing/invalid or unmatched")
    if actual.get("timing_policy") != TIMING_POLICY:
        errors.append(f"{label}.metadata.timing_policy: require {TIMING_POLICY}")
    if not str(actual.get("device", "")).startswith("npu:"):
        errors.append(f"{label}.metadata.device: require explicit NPU identity")
    if actual.get("precision") != "bf16-activations":
        errors.append(f"{label}.metadata.precision: require bf16-activations policy")
    return errors


def validate_splits(data: Any) -> list[str]:
    """Check split identities, canonical membership and explicit leakage attestations.

    Args:
        data: Mapping with splits, no_test_leakage and final_test_frozen.
    Returns:
        Violations; malformed JSON-shaped input fails closed without exceptions.
    """
    data = _mapping(data)
    errors, identities, members = [], set(), set()
    for flag in ("no_test_leakage", "final_test_frozen"):
        if data.get(flag) is not True:
            errors.append(f"data.{flag}: must be true")
    for role in ("train", "calibration", "tuning", "final_test"):
        split = _mapping(_mapping(data.get("splits")).get(role))
        identity, samples = split.get("identity"), split.get("sample_ids")
        if not _text(identity) or identity in identities:
            errors.append(f"data.{role}.identity: require distinct disjoint split identity")
        else:
            identities.add(identity)
        if not isinstance(samples, list) or not samples or not all(_text(s) for s in samples):
            errors.append(f"data.{role}.sample_ids: require nonempty canonical membership")
        elif len(set(samples)) != len(samples) or members.intersection(samples):
            errors.append(f"data.{role}.sample_ids: splits must be disjoint without duplicates")
        else:
            members.update(samples)
    return errors


def validate_evidence(evidence: Any, *, quantized: bool = False) -> list[str]:
    """Validate artifact/device evidence supplied by a trusted benchmark harness.

    Args:
        evidence: Artifact identity, process identities and successful check flags.
        quantized: Also require native NPU integer dispatch without float fallback.
    Returns:
        Violations, not a claim that the supplied attestations are authentic.
    """
    evidence = _mapping(evidence)
    errors = []
    for flag in ("actual_device", "no_mock", "functional", "serialization",
                 "fresh_process_reload", "uncontended"):
        if evidence.get(flag) is not True:
            errors.append(f"evidence.{flag}: must be true")
    for key in ("artifact", "export_process", "reload_process"):
        if not _text(evidence.get(key)):
            errors.append(f"evidence.{key}: required")
    if evidence.get("export_process") == evidence.get("reload_process"):
        errors.append("evidence.process: reload must occur in a fresh process")
    if quantized:
        dispatch = _mapping(evidence.get("native_dispatch"))
        if not (dispatch.get("operator") == "npu_weight_quant_batchmatmul"
                and dispatch.get("device") == "NPU"
                and _integer(dispatch.get("count"))
                and _positive(dispatch.get("device_time_us"))
                and _text(dispatch.get("trace"))
                and dispatch.get("annotation") is False
                and dispatch.get("floating_weight_fallback") is False):
            errors.append("evidence.native_dispatch: require observed native NPU quantized kernel trace")
    return errors


def evaluate_quality(baseline: Any, candidate: Any, *, limit: float) -> dict:
    """Compare final-test PPL against the original BF16 model.

    Args:
        baseline: Original model record with ppl and weight_format.
        candidate: Candidate record with ppl.
        limit: Positive maximum PPL ratio (1.03 or 1.10 for approved gates).
    Returns:
        Ratio, limit and violations; invalid metrics never produce acceptance.
    """
    baseline, candidate = _mapping(baseline), _mapping(candidate)
    errors = []
    if baseline.get("weight_format") != "bf16":
        errors.append("baseline.weight_format: original must be bf16")
    for label, value in (("baseline.ppl", baseline.get("ppl")),
                         ("candidate.ppl", candidate.get("ppl")), ("limit", limit)):
        if not _positive(value):
            errors.append(f"{label}: require finite positive number")
    ratio = None
    if not errors:
        ratio = candidate["ppl"] / baseline["ppl"]
        if not _positive(ratio) or candidate["ppl"] > limit * baseline["ppl"]:
            errors.append(f"candidate.ppl: exceeds {limit}x original BF16")
        if not _positive(ratio):
            ratio = None
    return dict(ratio=ratio, limit=limit, violations=errors)


def _run_rate(run: Any, metadata: dict, label: str) -> tuple:
    run = _mapping(run)
    errors = _metadata(run.get("metadata"), metadata, label)
    if run.get("mode") != "natural_eos":
        errors.append(f"{label}.mode: require natural_eos, not forced-token diagnostics")
    elapsed = run.get("elapsed_seconds")
    if not _positive(elapsed):
        errors.append(f"{label}.elapsed_seconds: require finite positive synchronized wall time")
    requests = run.get("requests")
    counts, stops = run.get("actual_tokens"), run.get("stop_reasons")
    valid_requests = (isinstance(requests, list) and bool(requests)
                      and len(requests) == metadata.get("batch"))
    if valid_requests:
        ids = []
        for request in requests:
            request = _mapping(request)
            if not _text(request.get("id")) or not _integer(request.get("max_new_tokens")):
                valid_requests = False
            else:
                ids.append(request["id"])
        valid_requests = valid_requests and len(set(ids)) == len(ids)
    if not valid_requests:
        errors.append(f"{label}.requests: require bounded unique requests matching batch")
    if not (valid_requests and isinstance(counts, list) and len(counts) == len(requests)
            and all(_integer(n) and n <= r["max_new_tokens"] for n, r in zip(counts, requests))):
        errors.append(f"{label}.actual_tokens: require positive actual counts within request bounds")
    elif not (isinstance(stops, list) and len(stops) == len(requests)
              and all(stop == "eos" or (stop == "length" and n == r["max_new_tokens"])
                      for stop, n, r in zip(stops, counts, requests))):
        errors.append(f"{label}.stop_reasons: require eos or reached length bound")
    rate = None
    if not errors:
        try:
            rate = sum(counts) / elapsed
        except OverflowError:
            rate = None
        if not _positive(rate):
            errors.append(f"{label}.throughput: require finite positive rate")
    return rate, errors


def evaluate_throughput(pairs: Any, metadata: Any) -> dict:
    """Evaluate alternating A=original/B=candidate EOS-aware throughput pairs.

    Args:
        pairs: At least three ordered pairs, each with baseline/candidate runs.
        metadata: Shared exact workload policy; all requests must match as well.
    Returns:
        Per-pair ratios, median, range and violations. Actual lengths may differ.
    """
    metadata = _mapping(metadata)
    errors, ratios, reference_requests = [], [], None
    if not isinstance(pairs, list):
        pairs = []
    if len(pairs) < 3:
        errors.append("pairs: require at least three alternating AB/BA pairs")
    previous = None
    for index, pair in enumerate(pairs):
        pair = _mapping(pair)
        order = pair.get("order")
        if order not in ("AB", "BA") or order == previous:
            errors.append(f"pairs[{index}].order: require alternating AB/BA")
        previous = order
        rates = []
        for side in ("baseline", "candidate"):
            run = _mapping(pair.get(side))
            label = f"pairs[{index}].{side}"
            rate, problems = _run_rate(run, metadata, label)
            errors.extend(problems)
            rates.append(rate)
            if reference_requests is None:
                reference_requests = run.get("requests")
            if run.get("requests") != reference_requests:
                errors.append(f"{label}.requests: must match all paired requests exactly")
        if all(_positive(rate) for rate in rates):
            ratio = rates[1] / rates[0]
            if not _positive(ratio):
                errors.append(f"pairs[{index}].ratio: require finite positive ratio")
            else:
                ratios.append(ratio)
                if ratio <= 1.0:
                    errors.append(f"pairs[{index}]: every pair must exceed 1.0x")
    middle = median(ratios) if ratios else None
    if middle is not None and middle < 1.20:
        errors.append("pairs.median: require at least 1.20x")
    return dict(ratios=ratios, median=middle,
                range=[min(ratios), max(ratios)] if ratios else None, violations=errors)


def evaluate_distillation(distillation: Any, candidate: Any, data: Any) -> dict:
    """Report KD quality benefit against same-initialization, same-budget CE.

    Args:
        distillation: CE model plus ce_training/kd_training provenance records,
            including matched optimizer/schedule/data-order hashes and integer seed.
        candidate: KD model record.
        data: Split registry used by both recovery runs.
    Returns:
        Absolute and relative PPL improvement, distinct from architecture speedup,
        plus violations. A nonpositive benefit is reported, not hidden or gated.
    """
    distillation, candidate, data = map(_mapping, (distillation, candidate, data))
    ce = _mapping(distillation.get("ce"))
    errors = _metadata(ce.get("metadata"), candidate.get("metadata"), "distillation.ce")
    errors.extend("distillation.ce." + e for e in validate_evidence(ce.get("evidence")))
    train_id = _mapping(_mapping(data.get("splits")).get("train")).get("identity")
    ce_train, kd_train = (_mapping(distillation.get(key)) for key in ("ce_training", "kd_training"))
    for key in ("initial_artifact", "student_architecture", "token_budget",
                "consumed_tokens", "train_split", "optimizer_config_sha256",
                "lr_schedule_sha256", "seed", "data_order_sha256"):
        left, right = ce_train.get(key), kd_train.get(key)
        if key == "seed":
            valid = type(left) is int and left >= 0
        elif key in ("token_budget", "consumed_tokens"):
            valid = _integer(left)
        else:
            valid = _text(left)
        if not valid or type(left) is not type(right) or left != right:
            errors.append(f"distillation.{key}: require matched same-init/same-budget CE control")
    if ce_train.get("objective") != "ce_only" or kd_train.get("objective") != "ce_plus_kd":
        errors.append("distillation.objective: require CE-only control and CE-plus-KD recovery")
    for training in (ce_train, kd_train):
        if training.get("train_split") != train_id or not _text(train_id):
            errors.append("distillation.train_split: must use registered training split")
        if training.get("consumed_tokens") != training.get("token_budget"):
            errors.append("distillation.consumed_tokens: require full matched token budget")
    improvement = relative = None
    if not _positive(ce.get("ppl")) or not _positive(candidate.get("ppl")):
        errors.append("distillation.ppl: require finite positive CE and KD PPL")
    else:
        improvement = ce["ppl"] - candidate["ppl"]
        relative = improvement / ce["ppl"]
        if not math.isfinite(relative):
            errors.append("distillation.ppl: nonfinite relative improvement")
            relative = None
    return dict(ppl_improvement=improvement, relative_ppl_improvement=relative,
                quality_improved=improvement > 0 if improvement is not None else None,
                violations=errors)


def evaluate_compression(*, kind: str = "", baseline: Any = None,
                         candidate: Any = None, pairs: Any = None,
                         data: Any = None, distillation: Any = None) -> dict:
    """Combine all gates for one candidate/workload without silently passing.

    Args:
        kind: ptq, qat, pruning or distillation.
        baseline: Original BF16 record (metadata, ppl, weight_format, evidence).
        candidate: Corresponding compressed model record.
        pairs: Alternating warm EOS-aware generation pairs.
        data: Disjoint train/calibration/tuning/final-test split registry.
        distillation: Required matched CE control when kind is distillation.
    Returns:
        JSON-shaped accepted flag, violations and separate quality/throughput/KD
        summaries. Malformed sections produce violations, not successful defaults.
    """
    baseline, candidate, data = map(_mapping, (baseline, candidate, data))
    errors = validate_splits(data)
    if kind not in ("ptq", "qat", "pruning", "distillation"):
        errors.append("kind: require ptq, qat, pruning or distillation")
    metadata = _mapping(baseline.get("metadata"))
    final_id = _mapping(_mapping(data.get("splits")).get("final_test")).get("identity")
    for label, record in (("baseline", baseline), ("candidate", candidate)):
        errors.extend(_metadata(record.get("metadata"), metadata, label))
        if _mapping(record.get("metadata")).get("split") != final_id or not _text(final_id):
            errors.append(f"{label}.metadata.split: require frozen final_test identity")
        errors.extend(label + "." + e for e in validate_evidence(
            record.get("evidence"), quantized=label == "candidate" and kind in ("ptq", "qat")))
    if kind in ("ptq", "qat") and candidate.get("weight_format") != "int8":
        errors.append("candidate.weight_format: initial native contract requires int8")
    quality = evaluate_quality(baseline, candidate, limit=1.03 if kind in ("ptq", "qat") else 1.10)
    throughput = evaluate_throughput(pairs, metadata)
    errors.extend(quality["violations"])
    errors.extend(throughput["violations"])
    kd = None
    if kind == "distillation":
        kd = evaluate_distillation(distillation, candidate, data)
        errors.extend(kd["violations"])
    return dict(accepted=not errors, violations=errors, quality=quality,
                throughput=throughput, distillation=kd)

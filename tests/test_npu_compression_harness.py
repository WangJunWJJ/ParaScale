# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Small real CPU models exercise the bounded NPU harness artifact contracts."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tests.benchmarks.scripts import validate_npu_compression as harness  # noqa: E402
from tests.test_causal_lm_workload import model_path as model_path  # noqa: E402


@pytest.mark.parametrize("mode", ["ptq", "qat", "prune"])
def test_real_export_evaluation_and_independent_reload(model_path, tmp_path, monkeypatch, mode):
    from parascale.data.text import prepare_token_corpus
    from parascale.workloads.causal_lm_inference import CausalLmInferenceModel
    from parascale.workloads.specs.causal_lm_inference import CausalLmInferenceSpec

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    for split, text in (("train", "a b c d a b c\n" * 4), ("val", "d c b a d c b\n" * 4)):
        source = tmp_path / f"{split}.txt"
        source.write_text(text, encoding="utf-8")
        prepare_token_corpus(source, tmp_path / split, tokenizer=tokenizer)
    args = harness.parser().parse_args(["--model", str(model_path), "--train-corpus", str(tmp_path / "train"),
        "--eval-corpus", str(tmp_path / "val"), "--output", str(tmp_path / "out"), "--mode", mode,
        "--device", "cpu", "--steps", "4", "--eval-batches", "2", "--seq-length", "4", "--alignment", "1"])
    harness.validate_args(args)
    manifest = harness.prepare(args)
    if mode == "qat":
        assert manifest["qat"]["nonzero_weight_gradient_steps"] == 4
        assert manifest["qat"]["changed_projection_weights"]
        assert all(step["projection_weight_gradient_max_abs"] > 0 for step in manifest["qat"]["step_records"])
    if mode == "prune":
        assert manifest["pruning"]["parameters_after"] < manifest["pruning"]["parameters_before"]
    else:
        assert manifest["export"]["floating_state_dtypes"] == ["torch.float32"]
        assert manifest["export"]["runtime_dtype_cast_before_export"] is False
        assert not list((args.output / "candidate").glob("*.safetensors"))
        assert not list((args.output / "candidate").glob("*.bin"))
    real_run = harness.subprocess.run
    def without_original(*positional, **kwargs):
        hidden = model_path.with_name("unavailable-original")
        model_path.rename(hidden)
        try:
            return real_run(*positional, **kwargs)
        finally:
            hidden.rename(model_path)
    monkeypatch.setattr(harness.subprocess, "run", without_original)
    report = harness.evaluate(args)
    assert report["candidate"]["tokens"] == 6
    assert report["reload"]["metrics"]["logits_max_abs_error"] == 0
    assert report["quality_scope"] == "TUNING_ONLY"
    assert report["final_quality_accepted"] is False
    assert report["speed_accepted"] is False
    spec = CausalLmInferenceSpec(model_path=str(args.output / "candidate"), input_path=str(tmp_path / "val.txt"),
        device="cpu", precision="fp32", execution="float" if mode == "prune" else "reference",
        artifact_path=None if mode == "prune" else str(args.output / "candidate.pt"),
        max_input_tokens=4, max_new_tokens=2)
    product = CausalLmInferenceModel(spec)
    product.eval()
    batch = product.prepare_batch({"prompts": ["a b"], "ids": ["test"]})
    product.generate(batch)
    product.close()


def test_finite_windows_and_pinned_hash(model_path, tmp_path):
    from parascale.data.text import prepare_token_corpus

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    source = tmp_path / "text.txt"
    source.write_text("a b c\n", encoding="utf-8")
    metadata = prepare_token_corpus(source, tmp_path / "data", tokenizer=tokenizer)
    with pytest.raises(ValueError, match="pinned"):
        harness.open_corpus(tmp_path / "data", metadata["tokenizer"], "bad")
    corpus = harness.open_corpus(tmp_path / "data", metadata["tokenizer"])
    with pytest.raises(ValueError, match="finite"):
        list(harness.windows(corpus, 4, 2))


def test_npu_sync_is_not_cuda_or_noop(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=calls.append), raising=False)
    monkeypatch.setattr(torch, "device", lambda value: SimpleNamespace(type="npu"))
    harness.sync("npu:2")
    assert calls == ["npu:2"]


def test_nonfinite_evaluation_fails():
    class Broken(torch.nn.Module):
        def forward(self, input_ids):
            return SimpleNamespace(logits=torch.full((1, 4, 7), float("nan")))
    with pytest.raises(RuntimeError, match="nonfinite"):
        harness.evaluate_model(Broken(), [{"input_ids": torch.ones(1, 4, dtype=torch.long)}], "cpu")


def test_compact_recovery_matched_product_training_export_and_reload(model_path, tmp_path, monkeypatch):
    import json

    from parascale.data.text import prepare_token_corpus
    from parascale.workloads.causal_lm_model import load_causal_lm_model

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    for split, text in (("train", "a b c d a b c\n" * 4), ("val", "d c b a d c b\n" * 4)):
        source = tmp_path / f"{split}.txt"
        source.write_text(text, encoding="utf-8")
        prepare_token_corpus(source, tmp_path / split, tokenizer=tokenizer)
    args = harness.parser().parse_args(["--model", str(model_path), "--train-corpus", str(tmp_path / "train"),
        "--eval-corpus", str(tmp_path / "val"), "--output", str(tmp_path / "out"), "--mode", "prune",
        "--device", "cpu", "--steps", "2", "--eval-batches", "2", "--seq-length", "4", "--alignment", "1"])
    harness.prepare(args)
    args.stage, args.recovery = "recover", "ce"
    args.student = args.output / "candidate"
    args.teacher_checkpoint = tmp_path / "teacher.pt"
    teacher = load_causal_lm_model(model_path)
    torch.save(teacher.state_dict(), args.teacher_checkpoint)
    del teacher
    initial = harness.digest(args.student / "model.safetensors")
    real_run = harness.subprocess.run
    reloads = []
    def isolated_reload(command, **kwargs):
        moved = []
        for source in (model_path, args.student, args.teacher_checkpoint):
            target = source.with_name(source.name + "-unavailable")
            source.rename(target)
            moved.append((source, target))
        try:
            reloads.append(command)
            return real_run(command, **kwargs)
        finally:
            for source, target in moved:
                target.rename(source)
    monkeypatch.setattr(harness.subprocess, "run", isolated_reload)
    ce = harness.recover(args)
    args.recovery, args.steps = "kd", 3
    with pytest.raises(ValueError, match="matched recovery contract"):
        harness.recover(args)
    assert not (args.output / "kd").exists()
    args.steps = 2
    kd = harness.recover(args)
    assert len(reloads) == 2
    assert initial == harness.digest(args.student / "model.safetensors")
    assert ce["recovery_contract"] == kd["recovery_contract"]
    assert ce["training"]["global_step"] == kd["training"]["global_step"] == 2
    assert ce["public_export"]["step"] == kd["public_export"]["step"] == 2
    assert kd["teacher_checkpoint"]["exact_original_wrapper_match"]
    assert ce["changed_projection_weights"] and kd["changed_projection_weights"]
    comparison = json.loads((args.output / "recovery-comparison.json").read_text())
    assert comparison["harness_sha256"] == harness.digest(harness.__file__)
    assert not comparison["kd_benefit_accepted"] and not comparison["speed_accepted"]
    for mode in ("ce", "kd"):
        report = json.loads((args.output / mode / "report.json").read_text())
        assert report["split_separation"] == "disjointness_unverified"
        assert report["reload"]["metrics"]["logits_max_abs_error"] == 0


def test_baseline_tokenizer_drift_rejected_before_evaluation(tmp_path, monkeypatch):
    import json

    from parascale.workloads import causal_lm_assets, causal_lm_model

    args = harness.parser().parse_args(["--model", str(tmp_path / "model"), "--train-corpus", "train",
        "--eval-corpus", "val", "--output", str(tmp_path / "out"), "--mode", "prune", "--device", "cpu"])
    args.output.mkdir()
    manifest = {key: getattr(args, key) for key in ("mode", "seq_length", "eval_batches", "steps")}
    manifest.update(tokenizer_identity="original", tuning={}, tuning_windows=[],
                    source_model=str(args.model.resolve()), source_assets_sha256={})
    (args.output / "prepared.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(harness, "open_corpus", lambda *a: SimpleNamespace(identity={}))
    monkeypatch.setattr(harness, "window_hashes", lambda *a: [])
    monkeypatch.setattr(causal_lm_assets, "model_asset_hashes", lambda *a: {})
    monkeypatch.setattr(causal_lm_model, "load_causal_lm_model", lambda *a: SimpleNamespace(tokenizer_identity="changed"))
    with pytest.raises(ValueError, match="baseline tokenizer"):
        harness.evaluate(args)


def test_shifted_corpus_copy_is_explicitly_unverified(model_path, tmp_path):
    from parascale.data.text import TokenCorpus, prepare_token_corpus

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    for split, text in (("train", "a b c d a b c d\n"), ("val", "b c d a b c d\n")):
        source = tmp_path / f"{split}.txt"
        source.write_text(text, encoding="utf-8")
        prepare_token_corpus(source, tmp_path / split, tokenizer=tokenizer)
    assert (TokenCorpus(tmp_path / "train").tokens[1:] == TokenCorpus(tmp_path / "val").tokens).all()
    args = harness.parser().parse_args(["--model", str(model_path), "--train-corpus", str(tmp_path / "train"),
        "--eval-corpus", str(tmp_path / "val"), "--output", str(tmp_path / "out"), "--mode", "prune",
        "--device", "cpu", "--steps", "1", "--eval-batches", "1", "--seq-length", "4", "--alignment", "1"])
    prepared = harness.prepare(args)
    assert set(prepared["train_windows"]).isdisjoint(prepared["tuning_windows"])
    assert prepared["split_separation"] == "disjointness_unverified"
    assert not prepared["final_quality_accepted"]


def test_teacher_checkpoint_must_be_exact_original_not_just_same_shapes(model_path, tmp_path):
    from parascale.workloads.causal_lm_model import load_causal_lm_model

    teacher = load_causal_lm_model(model_path)
    state = teacher.state_dict()
    next(iter(state.values())).add_(1)
    checkpoint = tmp_path / "different-teacher.pt"
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="differs from original"):
        harness.verify_teacher_checkpoint(SimpleNamespace(model=model_path, teacher_checkpoint=checkpoint))

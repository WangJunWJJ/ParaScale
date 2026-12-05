# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Bounded local-model compression checks; validation windows are TUNING only.

Prepare writes canonical deployment assets. Evaluate compares BF16 baseline and
loaded candidate, then launches a fresh candidate-only reload process. No final
quality or speed acceptance is performed. CPU execution is a correctness smoke.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", type=Path)
    result.add_argument("--train-corpus", type=Path)
    result.add_argument("--eval-corpus", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--mode", choices=("ptq", "qat", "prune"), required=True)
    result.add_argument("--stage", choices=("all", "prepare", "evaluate", "reload", "recover"), default="all")
    result.add_argument("--recovery", choices=("ce", "kd"))
    result.add_argument("--student", type=Path, help="Immutable physical-prune candidate directory")
    result.add_argument("--teacher-checkpoint", type=Path, help="Existing exact FP32 original wrapper state; never created implicitly")
    result.add_argument("--steps", type=int, default=4)
    result.add_argument("--eval-batches", type=int, default=4)
    result.add_argument("--seq-length", type=int, default=128)
    result.add_argument("--keep-ratio", type=float, default=0.75)
    result.add_argument("--alignment", type=int, default=128)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--device", default="npu:0")
    result.add_argument("--train-sha256")
    result.add_argument("--eval-sha256")
    result.add_argument("--timeout", type=int, default=3600)
    return result


def validate_args(args):
    if min(args.steps, args.eval_batches, args.alignment, args.timeout) < 1 or args.seq_length < 2:
        raise ValueError("budgets must be positive and seq-length >= 2")
    if not 0 < args.keep_ratio < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("invalid keep-ratio or learning-rate")
    if args.device != "cpu" and args.device != "npu" and not (
        args.device.startswith("npu:") and args.device[4:].isdigit()
    ):
        raise ValueError("device must be cpu or npu[:index]")
    if args.stage != "reload" and (args.model is None or args.train_corpus is None):
        raise ValueError("model and train-corpus are required outside reload")
    output = args.output.resolve()
    for value in (args.model, args.train_corpus, args.eval_corpus):
        if value is not None:
            source = value.resolve()
            if output.is_relative_to(source) or source.is_relative_to(output):
                raise ValueError("output must not overlap inputs")
    if args.train_corpus and args.train_corpus.resolve() == args.eval_corpus.resolve():
        raise ValueError("training and tuning corpora must be distinct")
    if args.stage == "recover":
        if args.mode != "prune" or args.student is None or args.recovery is None:
            raise ValueError("recover requires mode=prune, student and recovery")
        if args.recovery == "kd" and args.teacher_checkpoint is None:
            raise ValueError("KD requires an explicit existing --teacher-checkpoint")
        destination = (args.output / args.recovery).resolve()
        for source in (args.student, args.teacher_checkpoint, args.model, args.train_corpus, args.eval_corpus):
            if source is not None and (destination.is_relative_to(source.resolve()) or source.resolve().is_relative_to(destination)):
                raise ValueError("recovery destination must not overlap inputs")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def sync(device):
    import torch

    if torch.device(device).type == "npu":
        torch.npu.synchronize(device)


def release(device):
    import torch

    gc.collect()
    if torch.device(device).type == "npu":
        sync(device)
        torch.npu.empty_cache()


def open_corpus(path, identity, expected=None):
    from parascale.data.text import TokenCorpus

    corpus = TokenCorpus(path, expected_tokenizer=identity)
    if expected is not None and corpus.identity["sha256"] != expected:
        raise ValueError("pinned corpus hash mismatch")
    return corpus


def windows(corpus, length, count):
    from parascale.data.text import TokenBatchCursor

    cursor = TokenBatchCursor(corpus, batch_size=1, sequence_length=length,
                              shuffle=False, repeat=False)
    if cursor.batches_per_epoch < count:
        raise ValueError("corpus cannot supply requested finite window")
    stream = iter(cursor)
    for _ in range(count):
        yield {"input_ids": next(stream)["input_ids"]}


def window_hashes(corpus, length, count):
    return [hashlib.sha256(batch["input_ids"].numpy().tobytes()).hexdigest()
            for batch in windows(corpus, length, count)]


def train_qat(model, batches, device, learning_rate):
    import torch
    import torch.nn.functional as F

    tracked = {name: layer.weight for name, layer in model.named_modules()
               if hasattr(layer, "weight_fake_quant")}
    if not tracked:
        raise RuntimeError("QAT prepared no quantized projection weights")
    def weight_hash(value):
        return hashlib.sha256(value.detach().float().cpu().numpy().tobytes()).hexdigest()
    before = {name: weight_hash(value) for name, value in tracked.items()}
    # FP32 master weights and real SGD updates keep the bounded probe memory small.
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    model.train()
    steps = 0
    records = []
    for batch in batches:
        ids = batch["input_ids"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=ids).logits.float()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite QAT loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("nonfinite QAT gradient")
        if not any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in tracked.values()):
            raise RuntimeError("QAT projection weights have no nonzero gradients")
        gradient_max = max(p.grad.detach().abs().max().item()
                           for p in tracked.values() if p.grad is not None)
        optimizer.step()
        sync(device)
        steps += 1
        records.append({"step": steps, "loss_fp32": loss.item(),
                        "projection_weight_gradient_max_abs": gradient_max})
    changed = [name for name, value in tracked.items() if weight_hash(value) != before[name]]
    if not steps or not changed:
        raise RuntimeError("QAT projection weights did not update")
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("nonfinite QAT weights")
    optimizer.zero_grad(set_to_none=True)
    return {"steps": steps, "nonzero_weight_gradient_steps": steps,
            "changed_projection_weights": changed, "optimizer": "SGD", "master_dtype": "float32",
            "learning_rate": learning_rate, "step_records": records}


def prepare(args):
    import torch
    from transformers import AutoTokenizer

    from parascale.quantization import (
        PostTrainingQuantization,
        QuantizationAwareTraining,
        QuantizationConfig,
    )
    from parascale.workloads.causal_lm_assets import model_asset_hashes
    from parascale.workloads.causal_lm_model import load_causal_lm_model

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("prepare requires an empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    source_assets = model_asset_hashes(args.model)
    model = load_causal_lm_model(args.model).eval()
    if args.seq_length > model.config.max_position_embeddings:
        raise ValueError("sequence length exceeds model context capacity")
    train = open_corpus(args.train_corpus, model.tokenizer_identity, args.train_sha256)
    tuning = open_corpus(args.eval_corpus, model.tokenizer_identity, args.eval_sha256)
    train_hashes = window_hashes(train, args.seq_length, args.steps)
    eval_hashes = window_hashes(tuning, args.seq_length, args.eval_batches)
    if train.identity["sha256"] == tuning.identity["sha256"] or set(train_hashes) & set(eval_hashes):
        raise ValueError("training and tuning corpus/windows overlap")
    assets = args.output / "candidate"
    assets.mkdir()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    tokenizer.save_pretrained(assets)
    model.config.save_pretrained(assets)
    report = {"mode": args.mode, "seq_length": args.seq_length, "steps": args.steps,
              "eval_batches": args.eval_batches, "train": train.identity, "tuning": tuning.identity,
              "train_windows": train_hashes, "tuning_windows": eval_hashes,
              "tokenizer_identity": model.tokenizer_identity,
              "source_assets_sha256": source_assets, "seed": 42,
              "source_model": str(args.model.resolve()), "preparation_device": "cpu" if args.mode == "prune" else args.device,
              "quality_scope": "TUNING_ONLY", "final_quality_accepted": False, "speed_accepted": False,
              "split_separation": "disjointness_unverified",
              "split_separation_note": "Distinct prefix hashes reject exact duplicates, not shifted or partial overlap."}
    if args.mode == "prune":
        from parascale.pruning.llama import prune_llama_mlp

        candidate, report["pruning"] = prune_llama_mlp(model.model, keep_ratio=args.keep_ratio, alignment=args.alignment)
        candidate.save_pretrained(assets, safe_serialization=True)
        report["export"] = {"api": "save_pretrained", "format": "hf_safetensors",
                            "preparation_device": "cpu", "physical_pruning": True}
    else:
        config = QuantizationConfig(enabled=True, mode=args.mode, bits=8, calib_batches=args.steps,
                                    exclude_modules=["lm_head"], quantize_activations=False)
        engine = (PostTrainingQuantization if args.mode == "ptq" else QuantizationAwareTraining)(model, config)
        prepared = engine.prepare().to(args.device)
        batches = windows(train, args.seq_length, args.steps)
        if args.mode == "ptq":
            engine.calibrate(({key: value.to(args.device) for key, value in batch.items()} for batch in batches))
            engine.convert()
        else:
            report["qat"] = train_qat(prepared, batches, args.device, args.learning_rate)
            engine.freeze_observer()
        engine.export(str(args.output / "candidate.pt"))
        sync(args.device)
        canonical = engine.quantized_model
        floating_dtypes = sorted({str(value.dtype) for value in canonical.state_dict().values()
                                 if isinstance(value, torch.Tensor) and value.is_floating_point()})
        if floating_dtypes != ["torch.float32"]:
            raise RuntimeError("canonical export must retain FP32 floating state")
        report["export"] = {"api": type(engine).__name__ + ".export",
                            "format": "parascale.reference_quantization",
                            "wrapper": type(canonical).__module__ + "." + type(canonical).__name__,
                            "floating_state_dtypes": floating_dtypes,
                            "runtime_dtype_cast_before_export": False}
    report["files"] = {str(path.relative_to(args.output)): digest(path)
                       for path in args.output.rglob("*") if path.is_file()}
    write_json(args.output / "prepared.json", report)
    return report


def load_candidate(args, manifest):
    import torch

    from parascale.quantization import (
        load_quantized_model,
        prepare_quantized_inference_model,
    )
    from parascale.workloads.causal_lm_model import load_causal_lm_model

    for name, expected in manifest["files"].items():
        if digest(args.output / name) != expected:
            raise ValueError("deployment artifact changed")
    model = load_causal_lm_model(args.output / "candidate", from_config=args.mode != "prune")
    if args.mode != "prune":
        model, _, _ = load_quantized_model(str(args.output / "candidate.pt"), model)
    model = model.eval().to(device=args.device, dtype=torch.bfloat16)
    model.requires_grad_(False)
    fusion = None
    if args.mode != "prune" and args.device.startswith("npu"):
        model, fusion = prepare_quantized_inference_model(model, inplace=True, backend="npu_int8")
    if any(str(p.device) != str(torch.device(args.device)) for p in model.parameters()) and args.device != "npu":
        raise RuntimeError("candidate parameter device mismatch")
    return model, {"fusion": fusion,
                   "loader": "load_causal_lm_model" if args.mode == "prune" else "load_causal_lm_model(from_config=True) + load_quantized_model",
                   "wrapper": type(model).__module__ + "." + type(model).__name__,
                   "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
                   "parameter_devices": sorted({str(p.device) for p in model.parameters()}),
                   "original_weights_used": False}


def evaluate_model(model, batches, device, *, save=None, reference=None, parity=False):
    import torch
    import torch.nn.functional as F

    total = 0.0
    tokens = 0
    maximum = 0.0
    if save:
        save.mkdir(exist_ok=True)
    sync(device)
    with torch.inference_mode():
        for index, batch in enumerate(batches):
            ids = batch["input_ids"].to(device)
            logits = model(input_ids=ids).logits.float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("nonfinite evaluation logits")
            total += F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                     ids[:, 1:].reshape(-1), reduction="sum").item()
            tokens += ids[:, 1:].numel()
            cpu = logits.cpu()
            if reference:
                expected = torch.load(reference / f"{index}.pt", map_location="cpu", weights_only=True)
                maximum = max(maximum, (cpu - expected).abs().max().item())
                if parity:
                    torch.testing.assert_close(cpu, expected, rtol=1e-5, atol=1e-5)
            if save:
                torch.save(cpu, save / f"{index}.pt")
    sync(device)
    if not tokens:
        raise ValueError("empty evaluation")
    loss = total / tokens
    perplexity = math.exp(loss)
    if not math.isfinite(perplexity):
        raise RuntimeError("nonfinite perplexity")
    return {"cross_entropy_fp32": loss, "perplexity": perplexity, "tokens": tokens,
            "logits_max_abs_error": maximum}


def reload_command(args):
    command = [sys.executable, str(Path(__file__).resolve()), "--stage", "reload",
               "--output", str(args.output.resolve()), "--eval-corpus", str(args.eval_corpus.resolve()),
               "--mode", args.mode, "--device", args.device, "--seq-length", str(args.seq_length),
               "--eval-batches", str(args.eval_batches), "--steps", str(args.steps)]
    if args.eval_sha256:
        command += ["--eval-sha256", args.eval_sha256]
    return command


def evaluate(args):
    import torch
    import transformers

    from parascale.workloads.causal_lm_assets import model_asset_hashes
    from parascale.workloads.causal_lm_model import load_causal_lm_model

    manifest = json.loads((args.output / "prepared.json").read_text(encoding="utf-8"))
    for key in ("mode", "seq_length", "eval_batches", "steps"):
        if manifest[key] != getattr(args, key):
            raise ValueError(f"prepared contract mismatch: {key}")
    corpus = open_corpus(args.eval_corpus, manifest["tokenizer_identity"], args.eval_sha256)
    if corpus.identity != manifest["tuning"] or window_hashes(corpus, args.seq_length, args.eval_batches) != manifest["tuning_windows"]:
        raise ValueError("tuning window changed")
    def batches():
        return windows(corpus, args.seq_length, args.eval_batches)
    if args.stage == "reload":
        model, execution = load_candidate(args, manifest)
        result = evaluate_model(model, batches(), args.device, reference=args.output / "candidate-logits", parity=True)
        write_json(args.output / "reload.json", {"pid": os.getpid(), "metrics": result, "execution": execution,
                                                 "original_weights_used": False})
        return result
    if str(args.model.resolve()) != manifest["source_model"]:
        raise ValueError("baseline model differs from preparation source")
    if model_asset_hashes(args.model) != manifest["source_assets_sha256"]:
        raise ValueError("baseline model assets changed after preparation")
    model = load_causal_lm_model(args.model)
    if model.tokenizer_identity != manifest["tokenizer_identity"]:
        raise ValueError("baseline tokenizer identity changed after preparation")
    model = model.eval().to(device=args.device, dtype=torch.bfloat16)
    baseline = evaluate_model(model, batches(), args.device, save=args.output / "baseline-logits")
    del model
    release(args.device)
    model, execution = load_candidate(args, manifest)
    candidate = evaluate_model(model, batches(), args.device, save=args.output / "candidate-logits",
                               reference=args.output / "baseline-logits")
    del model
    release(args.device)
    subprocess.run(reload_command(args), check=True, timeout=args.timeout,
                   env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    reloaded = json.loads((args.output / "reload.json").read_text(encoding="utf-8"))
    if not math.isclose(candidate["cross_entropy_fp32"], reloaded["metrics"]["cross_entropy_fp32"], rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError("fresh-process quality mismatch")
    report = {"status": "bounded_correctness_passed", "quality_scope": "TUNING_ONLY",
              "split_separation": "disjointness_unverified",
              "final_quality_accepted": False, "speed_accepted": False,
              "performance": "not_measured; public-generation final gates pending",
              "baseline": baseline, "candidate": candidate, "reload": reloaded, "execution": execution,
              "canonical_export": manifest["export"], "qat": manifest.get("qat"),
              "tuning_perplexity_ratio": candidate["perplexity"] / baseline["perplexity"],
              "device": args.device, "precision": "bf16", "torch": str(torch.__version__),
              "transformers": transformers.__version__, "harness_sha256": digest(__file__)}
    if args.device.startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    write_json(args.output / "report.json", report)
    return report


def recovery_config(args, destination):
    """Identical native FP32 optimizer/data policy; only KD adds a teacher."""
    config = {
        "parascale": {"training_backend": "native", "precision": "fp32"},
        "training": {"workload": "causal_lm", "max_steps": args.steps, "seed": 42,
                     "checkpoint_dir": str(destination / "checkpoints"), "checkpoint_interval": args.steps},
        "model": {"pretrained_model_name_or_path": str(args.student.resolve()), "attention_backend": "sdpa"},
        "data": {"type": "token_corpus", "path": str(args.train_corpus.resolve()), "batch_size": 1,
                 "sequence_length": args.seq_length, "seed": 42, "shuffle": False, "repeat": False},
        "optimizer": {"type": "adamw", "lr": args.learning_rate, "weight_decay": 0.0},
        "runtime": {"run_dir": str(destination / "run")},
    }
    if args.recovery == "kd":
        from copy import deepcopy

        teacher = deepcopy(config)
        teacher["model"]["pretrained_model_name_or_path"] = str(args.model.resolve())
        config["distillation"] = {"enabled": True, "task": "causal_lm", "alpha": 0.5, "temperature": 2.0,
                                  "teacher": {"config": teacher, "checkpoint": str(args.teacher_checkpoint.resolve())}}
    return config


def projection_hashes(model):
    return {name: hashlib.sha256(value.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, value in model.named_parameters() if name.endswith("_proj.weight")}


def verify_teacher_checkpoint(args):
    """Require exact original wrapper state, not merely compatible shapes."""
    import torch

    from parascale.workloads.causal_lm_model import load_causal_lm_model

    checkpoint_hash = digest(args.teacher_checkpoint)
    state = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(state, dict) and "backend_state" in state:
        state = state["backend_state"].get("model_state_dict")
    teacher = load_causal_lm_model(args.model)
    expected = teacher.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("teacher checkpoint must match exact original wrapper keys")
    for name, value in expected.items():
        actual = state[name]
        if not isinstance(actual, torch.Tensor) or actual.dtype != value.dtype or actual.shape != value.shape or not torch.equal(actual, value):
            raise ValueError(f"teacher checkpoint differs from original: {name}")
    if digest(args.teacher_checkpoint) != checkpoint_hash:
        raise ValueError("teacher checkpoint changed during verification")
    return {"path": str(args.teacher_checkpoint.resolve()), "sha256": checkpoint_hash,
            "bytes": args.teacher_checkpoint.stat().st_size, "exact_original_wrapper_match": True}


def recover(args):
    """Train once from immutable compact assets, publicly export, independently reload."""
    import torch

    from parascale.checkpoint.causal_lm_export import export_causal_lm_checkpoint
    from parascale.runtime.backends.devices import resolve_torch_device
    from parascale.runtime.lifecycle import is_distributed_launch
    from parascale.runtime.train_runner import run_train_from_config
    from parascale.workloads.causal_lm_assets import model_asset_hashes
    from parascale.workloads.causal_lm_model import load_causal_lm_model

    validate_args(args)
    if is_distributed_launch():
        raise ValueError("recovery requires single-process native FP32")
    actual_device = resolve_torch_device(torch, local_rank=0)
    if str(actual_device) != args.device:
        raise ValueError(f"native auto-selected {actual_device}, requested {args.device}; use isolated logical device 0")
    destination = args.output / args.recovery
    if destination.exists():
        raise FileExistsError("recovery requires a new ce/kd destination")
    origin_path = args.student.parent / "prepared.json"
    origin = json.loads(origin_path.read_text(encoding="utf-8"))
    if args.student.name != "candidate" or origin["mode"] != "prune" or not origin["export"].get("physical_pruning"):
        raise ValueError("student must be an original physical-prune candidate")
    for name, expected in origin["files"].items():
        if digest(args.student.parent / name) != expected:
            raise ValueError("initial pruning assets changed")
    source_assets = model_asset_hashes(args.model)
    if source_assets != origin["source_assets_sha256"]:
        raise ValueError("recovery teacher differs from pruning original")
    student_assets = model_asset_hashes(args.student)
    student = load_causal_lm_model(args.student)
    identity = student.tokenizer_identity
    if identity != origin["tokenizer_identity"]:
        raise ValueError("initial student tokenizer changed")
    before = projection_hashes(student)
    del student
    train = open_corpus(args.train_corpus, identity, args.train_sha256)
    tuning = open_corpus(args.eval_corpus, identity, args.eval_sha256)
    train_windows = window_hashes(train, args.seq_length, args.steps)
    tuning_windows = window_hashes(tuning, args.seq_length, args.eval_batches)
    if train.identity["sha256"] == tuning.identity["sha256"] or set(train_windows) & set(tuning_windows):
        raise ValueError("training and tuning exact windows overlap")
    config = recovery_config(args, destination)
    contract = {"student_assets_sha256": student_assets, "pruning_manifest_sha256": digest(origin_path),
                "teacher_assets_sha256": source_assets, "tokenizer_identity": identity,
                "steps": args.steps, "seed": 42, "optimizer": config["optimizer"], "data": config["data"],
                "train": train.identity, "tuning": tuning.identity, "train_windows": train_windows,
                "tuning_windows": tuning_windows, "precision": "fp32", "backend": "native",
                "device": args.device, "loss_tokens": args.steps * (args.seq_length - 1)}
    contract_path = args.output / "recovery-contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text(encoding="utf-8")) != contract:
        raise ValueError("matched recovery contract differs; use a new output root for another budget")
    teacher = verify_teacher_checkpoint(args) if args.recovery == "kd" else None
    args.output.mkdir(parents=True, exist_ok=True)
    if not contract_path.exists():
        with contract_path.open("x", encoding="utf-8") as stream:
            json.dump(contract, stream, indent=2, allow_nan=False)
    destination.mkdir()
    write_json(destination / "train-config.json", config)
    sync(args.device)
    training = run_train_from_config(config)
    sync(args.device)
    if training["global_step"] != args.steps or training["train_device"] != str(actual_device):
        raise RuntimeError("product recovery step/device mismatch")
    release(args.device)
    exported = export_causal_lm_checkpoint(training["checkpoint"], args.student, destination / "candidate")
    restored = load_causal_lm_model(destination / "candidate")
    after = projection_hashes(restored)
    changed = [name for name in before if before[name] != after[name]]
    del restored
    if not changed:
        raise RuntimeError("recovery did not update projection weights")
    if model_asset_hashes(args.student) != student_assets or model_asset_hashes(args.model) != source_assets:
        raise ValueError("source weights changed during recovery")
    if teacher and digest(args.teacher_checkpoint) != teacher["sha256"]:
        raise ValueError("teacher checkpoint changed during recovery")
    prepared = {"mode": "prune", "seq_length": args.seq_length, "steps": args.steps,
                "eval_batches": args.eval_batches, "tokenizer_identity": identity,
                "train": train.identity, "tuning": tuning.identity, "tuning_windows": tuning_windows,
                "source_model": str(args.model.resolve()), "source_assets_sha256": source_assets,
                "export": {"api": "export_causal_lm_checkpoint", "format": exported["format"]},
                "split_separation": "disjointness_unverified", "quality_scope": "TUNING_ONLY",
                "files": {str(path.relative_to(destination)): digest(path)
                          for path in (destination / "candidate").iterdir() if path.is_file()}}
    write_json(destination / "prepared.json", prepared)
    evaluation_args = argparse.Namespace(**vars(args))
    evaluation_args.output, evaluation_args.stage = destination, "evaluate"
    evaluation = evaluate(evaluation_args)
    result = {"recovery": args.recovery, "recovery_contract": contract, "teacher_checkpoint": teacher,
              "training": training, "public_export": exported, "changed_projection_weights": changed,
              "evaluation": evaluation, "harness_sha256": digest(__file__),
              "final_quality_accepted": False, "speed_accepted": False, "kd_benefit_accepted": False}
    write_json(destination / "recovery.json", result)
    pair = [args.output / mode / "recovery.json" for mode in ("ce", "kd")]
    if all(path.is_file() for path in pair):
        ce, kd = [json.loads(path.read_text(encoding="utf-8")) for path in pair]
        if ce["recovery_contract"] != kd["recovery_contract"]:
            raise ValueError("matched recovery contract changed")
        write_json(args.output / "recovery-comparison.json", {
            "quality_scope": "TUNING_ONLY", "split_separation": "disjointness_unverified",
            "kd_to_ce_perplexity_ratio": kd["evaluation"]["candidate"]["perplexity"] / ce["evaluation"]["candidate"]["perplexity"],
            "architecture": "identical compact initialization; no inference speed measured",
            "kd_benefit_accepted": False, "final_quality_accepted": False, "speed_accepted": False,
            "runs_sha256": {path.parent.name: digest(path) for path in pair}, "harness_sha256": digest(__file__)})
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    validate_args(args)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    if args.device.startswith("npu") and not (args.stage == "prepare" and args.mode == "prune"):
        import torch
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
    if args.stage in ("all", "prepare"):
        result = prepare(args)
        release("cpu" if args.mode == "prune" else args.device)
    if args.stage == "recover":
        result = recover(args)
    elif args.stage != "prepare":
        result = evaluate(args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

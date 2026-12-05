# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Torch-free command and safety contracts for bounded compression validation."""

import subprocess
import sys

import pytest

from tests.benchmarks.scripts import validate_npu_compression as harness


def test_help_without_site_packages():
    result = subprocess.run([sys.executable, "-S", harness.__file__, "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--eval-batches" in result.stdout


@pytest.mark.parametrize("option,value", [("--steps", "0"), ("--eval-batches", "0"),
    ("--seq-length", "1"), ("--keep-ratio", "nan"), ("--learning-rate", "inf")])
def test_invalid_budgets(option, value, tmp_path):
    args = harness.parser().parse_args(["--model", str(tmp_path / "model"),
        "--train-corpus", str(tmp_path / "train"), "--eval-corpus", str(tmp_path / "val"),
        "--output", str(tmp_path / "out"), "--mode", "ptq", option, value])
    with pytest.raises(ValueError):
        harness.validate_args(args)


def test_reload_command_has_no_original_model_or_train_path(tmp_path):
    args = harness.parser().parse_args(["--model", "secret-original", "--train-corpus",
        "secret-train", "--eval-corpus", str(tmp_path / "val"), "--output",
        str(tmp_path / "out"), "--mode", "qat"])
    command = harness.reload_command(args)
    assert "secret-original" not in command
    assert "secret-train" not in command
    assert "reload" in command


def test_output_cannot_overlap_inputs(tmp_path):
    args = harness.parser().parse_args(["--model", str(tmp_path), "--train-corpus",
        str(tmp_path / "train"), "--eval-corpus", str(tmp_path / "val"), "--output",
        str(tmp_path / "out"), "--mode", "prune"])
    with pytest.raises(ValueError, match="overlap"):
        harness.validate_args(args)


def test_recovery_configs_match_except_teacher_and_destinations(tmp_path):
    args = harness.parser().parse_args(["--stage", "recover", "--recovery", "ce",
        "--student", str(tmp_path / "initial"), "--model", str(tmp_path / "teacher"),
        "--teacher-checkpoint", str(tmp_path / "teacher.pt"), "--train-corpus", str(tmp_path / "train"),
        "--eval-corpus", str(tmp_path / "val"), "--output", str(tmp_path / "out"), "--mode", "prune"])
    ce = harness.recovery_config(args, tmp_path / "out" / "ce")
    args.recovery = "kd"
    kd = harness.recovery_config(args, tmp_path / "out" / "kd")
    assert ce["optimizer"] == kd["optimizer"]
    assert ce["data"] == kd["data"]
    assert ce["model"] == kd["model"]
    assert ce["training"]["max_steps"] == kd["training"]["max_steps"] == 4
    assert ce["training"]["seed"] == kd["training"]["seed"]
    assert kd["parascale"] == ce["parascale"] == {"training_backend": "native", "precision": "fp32"}
    assert "distillation" not in ce
    assert kd["distillation"]["teacher"]["checkpoint"] == str(args.teacher_checkpoint.resolve())


def test_recovery_requires_explicit_kd_checkpoint(tmp_path):
    args = harness.parser().parse_args(["--stage", "recover", "--recovery", "kd",
        "--student", str(tmp_path / "initial"), "--model", str(tmp_path / "teacher"),
        "--train-corpus", str(tmp_path / "train"), "--eval-corpus", str(tmp_path / "val"),
        "--output", str(tmp_path / "out"), "--mode", "prune"])
    with pytest.raises(ValueError, match="teacher-checkpoint"):
        harness.validate_args(args)

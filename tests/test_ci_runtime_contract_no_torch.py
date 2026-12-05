# -*- coding: utf-8 -*-
# @Time : 2026/11/21 下午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""CI must run Torch-dependent contract tests, not only collect-free tests."""

from pathlib import Path

import yaml


def test_ci_pins_runtime_and_runs_complete_cpu_suite():
    workflow = yaml.safe_load(
        (Path(__file__).parents[1] / ".github/workflows/ci.yml").read_text(
            encoding="utf-8"
        )
    )
    job = workflow["jobs"]["runtime-tests"]
    commands = [step.get("run", "") for step in job["steps"]]
    assert any(
        "torch==2.9.1" in command and "/whl/cpu" in command for command in commands
    )
    assert any("transformers==4.51.3" in command for command in commands)
    assert "python tests/run_tests.py" in commands
    assert job["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert (
        "parallel"
        in workflow["jobs"]["extras-resolution"]["strategy"]["matrix"]["extra"]
    )


def test_ci_covers_torch27_stage_adapter_without_claiming_npu_hardware():
    workflow = yaml.safe_load(
        (Path(__file__).parents[1] / ".github/workflows/ci.yml").read_text(
            encoding="utf-8"
        )
    )
    job = workflow["jobs"]["stage-torch27-contracts"]
    commands = [step.get("run", "") for step in job["steps"]]
    assert any(
        "torch==2.7.1" in command and "/whl/cpu" in command for command in commands
    )
    tests = next(command for command in commands if "pytest" in command and "-q" in command)
    for name in (
        "test_pipeline_eval_compat.py",
        "test_parallel_evaluation.py",
        "test_parallel_platform_no_torch.py",
        "test_parallel_checkpoint_platform_no_torch.py",
        "test_distributed_checkpoint.py",
        "test_dtensor_rng.py",
        "test_accelerator_recovery_dtensor.py",
    ):
        assert name in tests
    assert job["timeout-minutes"] <= 15

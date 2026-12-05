# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Asset-free contracts for the real TinyLlama CLI acceptance recipes."""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from parascale.commands.common import load_config_file
from parascale.runtime.stage_plan import build_stage_training_plan

ROOT = Path(__file__).resolve().parents[1]
GPU = "examples/gpu/example_012_native_parallel_training"
NPU = "examples/ascend/example_007_native_parallel_training"
CASES = [
    (GPU, "acceptance_tp2.yaml", "cuda", (1, 2, 1)),
    (GPU, "acceptance_pp2.yaml", "cuda", (1, 1, 2)),
    (NPU, "acceptance_tp2.yaml", "npu", (1, 2, 1)),
    (NPU, "acceptance_pp2.yaml", "npu", (1, 1, 2)),
    (NPU, "acceptance_3d.yaml", "npu", (2, 2, 2)),
]


@pytest.mark.parametrize("directory,name,accelerator,layout", CASES)
def test_real_tinyllama_acceptance_budget(directory, name, accelerator, layout):
    data = load_config_file(ROOT / directory / name)
    plan = build_stage_training_plan(data)
    assert plan.accelerator == accelerator
    assert (
        plan.topology.dp_size,
        plan.topology.tp_size,
        plan.topology.pp_size,
    ) == layout
    assert plan.config.precision == "fp32"
    assert plan.config.checkpoint_format == "rank"
    assert plan.ddp_comm_hook == "none"
    assert plan.workload.model_path == "/models/tinyllama"
    assert plan.workload.sequence_length == 128
    assert plan.workload.batch_size == 1
    assert plan.workload.shuffle is False and plan.workload.repeat is False
    assert plan.evaluation.data_path != plan.workload.data_path
    assert plan.evaluation.max_batches == 2
    assert plan.topology.global_batch_size(1) == 4
    assert plan.max_steps == plan.checkpoint_interval == 2
    assert plan.keep_last == 2
    assert plan.config_data["model"]["attention_backend"] == "sdpa"
    assert build_stage_training_plan(plan.config_data).to_dict() == plan.to_dict()
    assert plan.checkpoint_dir.as_posix().startswith("/data/checkpoints/")


def test_acceptance_paths_are_unique_and_gpu_npu_budgets_match():
    configs = [
        load_config_file(ROOT / directory / name) for directory, name, _, _ in CASES
    ]
    plans = [build_stage_training_plan(data) for data in configs]
    assert len({plan.checkpoint_dir for plan in plans}) == len(plans)
    assert len({data["runtime"]["run_dir"] for data in configs}) == len(configs)
    for gpu, npu in zip(plans[:2], plans[2:4]):
        assert gpu.workload == npu.workload
        assert gpu.evaluation == npu.evaluation
        assert gpu.optimizer_spec == npu.optimizer_spec
        assert gpu.topology == npu.topology


@pytest.mark.parametrize("directory,name,accelerator,layout", CASES)
def test_recipe_plan_and_dry_run_without_tensor_imports(
    directory, name, accelerator, layout
):
    script = """
import importlib.abc, json, sys
class BlockTensorImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "torch_npu", "transformers"}:
            raise AssertionError("tensor import during planning: " + fullname)
sys.meta_path.insert(0, BlockTensorImports())
from parascale.commands.common import load_config_file
from parascale.commands.plan import build_plan_payload
from parascale.commands.run import build_train_dry_run_payload
config = load_config_file(sys.argv[1])
plan = build_plan_payload(config)["native_stage_plan"]
dry = build_train_dry_run_payload(config)
assert plan["accelerator"] == dry["accelerator"] == sys.argv[2]
assert plan["world_size"] == dry["world_size"] == int(sys.argv[3])
print(json.dumps(plan))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(ROOT / directory / name),
            accelerator,
            str(layout[0] * layout[1] * layout[2]),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["checkpoint_format"] == "rank"


def test_acceptance_documented_commands_and_python_snippets():
    paths = [
        ROOT / "examples/acceptance/tinyllama_native_parallel/README.md",
        ROOT / NPU / "README.md",
        ROOT / GPU / "README.md",
    ]
    shared, npu, gpu = [path.read_text(encoding="utf-8") for path in paths]
    for text in (shared, npu, gpu):
        for snippet in re.findall(r"python - <<'PY'\n(.*?)\nPY", text, re.DOTALL):
            ast.parse(snippet)
    for command in ("prepare-text", "--dry-run", "--resume-latest", "--resume-step 2"):
        assert command in shared
    assert "inspect_stage_checkpoint" in shared
    assert "check_training(train, resume, 2" in shared
    assert "num_hidden_layers=22" in shared
    assert "num_attention_heads=32" in shared
    assert "num_key_value_heads=4" in shared
    assert "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" in npu
    assert "2.7.1.post4" in npu and "transformers==4.51.3" in npu
    assert "--target" in npu and "PYTHONPATH" in npu
    assert "CUDA_VISIBLE_DEVICES=0,1" in gpu and "2.9.1" in gpu

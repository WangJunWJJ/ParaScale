# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:01
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Benchmark registration ownership and compatibility contracts."""

import argparse
import ast
import importlib
import json
from pathlib import Path

import pytest

COMMANDS = Path(__file__).resolve().parents[1] / "parascale" / "commands"
OWNERS = [
    ("benchmark_matrix", "register_benchmark_matrix_parser", "benchmark-matrix"),
    ("stability", "register_stability_parser", "benchmark-stability"),
]


def test_shared_benchmark_helpers_depend_only_on_standard_library():
    tree = ast.parse((COMMANDS / "benchmark_common.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name == "argparse" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module == "__future__"


@pytest.mark.parametrize("module_name,register,command", OWNERS)
def test_workflow_has_no_back_import_to_benchmark_facade(module_name, register, command):
    tree = ast.parse((COMMANDS / f"{module_name}.py").read_text(encoding="utf-8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = "parascale.commands." + module
            imports.append(module)
            imports.extend(f"{module}.{alias.name}" for alias in node.names)
    assert "parascale.commands.benchmark" not in imports


@pytest.mark.parametrize("module_name,register,command", OWNERS)
def test_parser_handler_is_owned_by_its_workflow(module_name, register, command):
    module = importlib.import_module(f"parascale.commands.{module_name}")
    parser = argparse.ArgumentParser()
    getattr(module, register)(parser.add_subparsers())
    args = parser.parse_args([command, "--scenario", "vlm-lora-real"])
    assert args.func.__module__ == module.__name__


@pytest.mark.parametrize("module_name,register,command", OWNERS)
@pytest.mark.parametrize("result,expected", [
    ({"status": "ok", "returncode": 0}, 0),
    ({"status": "error", "returncode": 1}, 6),
    ({"status": "interrupted", "returncode": -9,
      "intentional_kill": True, "checkpoint_ok": True}, 0),
])
def test_registered_handler_preserves_output_and_exit_status(
    module_name, register, command, result, expected, monkeypatch, capsys, tmp_path
):
    module = importlib.import_module(f"parascale.commands.{module_name}")
    runner = "run_" + command.replace("-", "_") + "_from_args"
    payload = {"results": [result]}
    monkeypatch.setattr(module, runner, lambda args: payload)
    parser = argparse.ArgumentParser()
    getattr(module, register)(parser.add_subparsers())
    output = tmp_path / "payload.json"
    args = parser.parse_args([
        command, "--scenario", "vlm-lora-real", "--output", str(output),
        "--pipeline-cache", "--pipeline-cache-max-entries", "32",
        "--pipeline-cache-ttl-seconds", "120", "--cuda-prefetch",
    ])
    assert args.pipeline_cache is True
    assert args.pipeline_cache_max_entries == 32
    assert args.pipeline_cache_ttl_seconds == 120.0
    assert args.cuda_prefetch is True
    assert args.func(args) == expected
    assert capsys.readouterr().out == ""
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    args.output = None
    assert args.func(args) == expected
    assert json.loads(capsys.readouterr().out) == payload


def test_benchmark_facade_preserves_shared_helpers_and_entrypoints():
    facade = importlib.import_module("parascale.commands.benchmark")
    for module_name, _, command in OWNERS:
        module = importlib.import_module(f"parascale.commands.{module_name}")
        for name in ("cmd_" + command.replace("-", "_"),
                     "run_" + command.replace("-", "_") + "_from_args"):
            assert getattr(facade, name) is getattr(module, name, None)
    assert callable(facade.add_pipeline_cache_arguments)
    assert callable(facade.benchmark_payload_failed)
    assert callable(facade.apply_pipeline_cache_args)
    assert callable(facade.benchmark_matrix_scenario_config)

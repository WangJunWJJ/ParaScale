# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Worker-count aliases share central resolution and materialization."""

import json
from copy import deepcopy

import pytest

from parascale.config import ParaScaleConfig
from parascale.configuration import normalize_execution_config, resolve_config
from parascale.workloads.specs.clip import ClipContrastiveSpec

WORKERS = "data.dataloader_num_workers"
OVERRIDES = [
    ("strategy_updates", "strategy/tuner"),
    ("cli_overrides", "cli"),
    ("emergency_overrides", "emergency override"),
]


@pytest.mark.parametrize("workers", [0, 8])
@pytest.mark.parametrize("argument,source", OVERRIDES)
def test_worker_override_reaches_runtime_report_and_clip(argument, source, workers):
    original = {
        "parascale": {"dataloader_num_workers": 4},
        "training": {"workload": "clip_contrastive"},
        "data": {"num_workers": 2, "prefetch_factor": 3},
    }
    before = deepcopy(original)
    overrides = {argument: {WORKERS: workers}}
    resolved = resolve_config(original, **overrides)
    data, runtime = normalize_execution_config(original, **overrides)

    assert ClipContrastiveSpec.from_config(data).num_workers == workers
    assert runtime.dataloader_num_workers == workers
    assert data["parascale"]["dataloader_num_workers"] == workers
    assert data["data"]["num_workers"] == workers
    assert resolved.data["num_workers"] == workers
    assert resolved.field(WORKERS).value == workers
    assert resolved.field(WORKERS).source == source
    assert data["data"]["prefetch_factor"] == 3
    assert original == before


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize(
    "parascale",
    [{"dataloader_num_workers": 6}, {"data": {"dataloader_num_workers": 6}}],
)
def test_legacy_worker_alias_wins_over_user_parascale_setting(parascale, workers):
    original = {"parascale": parascale, "data": {"num_workers": workers}}
    resolved = resolve_config(original)
    data, runtime = normalize_execution_config(original)

    assert resolved.field(WORKERS).value == workers
    assert resolved.field(WORKERS).source == "user config"
    assert runtime.dataloader_num_workers == workers
    assert ClipContrastiveSpec.from_config(data).num_workers == workers
    assert [item["value"] for item in resolved.field(WORKERS).history][-2:] == [
        6, workers,
    ]


@pytest.mark.parametrize("argument,source", [(None, "user config"), *OVERRIDES])
def test_worker_renormalization_preserves_value_and_provenance(argument, source):
    original = {
        "parascale": {"dataloader_num_workers": 6},
        "data": {"num_workers": 2},
    }
    overrides = {argument: {WORKERS: 8}} if argument else {}
    expected = 8 if argument else 2
    initial = resolve_config(original, **overrides).field(WORKERS).to_dict()
    first, runtime = normalize_execution_config(original, **overrides)
    second, restored = normalize_execution_config(json.loads(json.dumps(first)))

    assert ClipContrastiveSpec.from_config(second).num_workers == expected
    assert second["data"]["num_workers"] == expected
    assert runtime.to_dict() == restored.to_dict()
    assert resolve_config(first).field(WORKERS).to_dict() == initial
    assert resolve_config(second).field(WORKERS).to_dict() == initial
    assert resolve_config(second).field(WORKERS).source == source
    assert second == first


def test_worker_override_priority_is_unchanged():
    data, runtime = normalize_execution_config(
        {"data": {"num_workers": 2}},
        strategy_updates={WORKERS: 5},
        cli_overrides={WORKERS: 8},
        emergency_overrides={WORKERS: 0},
    )
    assert ClipContrastiveSpec.from_config(data).num_workers == 0
    assert runtime.dataloader_num_workers == 0
    assert resolve_config(data).field(WORKERS).source == "emergency override"


def test_absent_worker_alias_keeps_default_and_is_not_injected():
    data, runtime = normalize_execution_config({})
    assert "num_workers" not in data.get("data", {})
    assert runtime.dataloader_num_workers == ParaScaleConfig().dataloader_num_workers
    assert ClipContrastiveSpec.from_config(data).num_workers == runtime.dataloader_num_workers
    assert resolve_config(data).field(WORKERS).source == "built-in defaults"


@pytest.mark.parametrize("argument,source", OVERRIDES)
def test_retained_override_source_wins_over_edited_legacy_alias(argument, source):
    first, _ = normalize_execution_config(
        {"data": {"num_workers": 2}}, **{argument: {WORKERS: 8}}
    )
    first["data"]["num_workers"] = 3
    before = deepcopy(first)
    second, runtime = normalize_execution_config(first)
    third, _ = normalize_execution_config(second)

    assert first == before
    assert runtime.dataloader_num_workers == 8
    assert second["parascale"]["dataloader_num_workers"] == 8
    assert second["data"]["num_workers"] == 8
    assert ClipContrastiveSpec.from_config(second).num_workers == 8
    assert resolve_config(second).field(WORKERS).source == source
    assert third == second

# -*- coding: utf-8 -*-
# @Time : 2026/6/22 下午7:17
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Compatibility exports for benchmark command entrypoints and helpers."""

from parascale.commands.benchmark_common import (
    add_pipeline_cache_arguments,
)
from parascale.commands.benchmark_common import (
    benchmark_payload_failed as benchmark_payload_failed,
)
from parascale.commands.benchmark_matrix import (
    cmd_benchmark_matrix,
    run_benchmark_matrix_from_args,
)
from parascale.commands.scenario import (
    apply_pipeline_cache_args,
    benchmark_matrix_scenario_config,
)
from parascale.commands.stability import (
    cmd_benchmark_stability,
    run_benchmark_stability_from_args,
)

__all__ = [
    "add_pipeline_cache_arguments",
    "apply_pipeline_cache_args",
    "benchmark_matrix_scenario_config",
    "cmd_benchmark_matrix",
    "cmd_benchmark_stability",
    "run_benchmark_matrix_from_args",
    "run_benchmark_stability_from_args",
]

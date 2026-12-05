# -*- coding: utf-8 -*-
# @Time : 2026/12/1 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Rank-local stage RNG scope, including host and DTensor random streams."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from parascale.parallel.platform import stage_rng_context

from .random_state import capture_rng_state, restore_rng_state


@contextmanager
def preserve_stage_rng(device: Any) -> Iterator[None]:
    """Never enumerate or initialize accelerators owned by other ranks."""
    host = capture_rng_state()
    try:
        with stage_rng_context(device):
            yield
    finally:
        restore_rng_state(host)

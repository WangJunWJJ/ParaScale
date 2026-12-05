# -*- coding: utf-8 -*-
# @Time : 2026/6/22 下午5:36
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Accelerator stream prefetch with explicit producer/consumer ownership."""

from __future__ import annotations

import time
from typing import Any, Iterator

from parascale.runtime.backends.devices import (
    move_batch_to_device,
    npu_is_available,
    resolve_torch_device,
)


class DeviceStreamPrefetchIterator:
    """Deliver batches on the caller's current stream with allocator protection.

    Accelerator inputs must be ready on their device's current stream when yielded.
    Consumers using another stream after next() must arrange their own handoff.
    Storage protection does not permit concurrent in-place mutation by the source.
    """

    def __init__(self, torch: Any, source: Iterator[Any], device: Any) -> None:
        self.torch = torch
        self.source = source
        self.device = device
        self.device_type = str(device).split(":", 1)[0]
        if self.device_type not in {"cuda", "npu"}:
            raise ValueError("Stream prefetch requires a CUDA or NPU device")
        self.accelerator = getattr(torch, self.device_type)
        self.stream = self.accelerator.Stream(device=device)
        self.next_batch: Any = None
        self.next_ready = False
        self.next_h2d_ms = 0.0
        self._preload()

    def __iter__(self) -> "DeviceStreamPrefetchIterator":
        return self

    def __next__(self) -> Any:
        if not self.next_ready:
            raise StopIteration
        wait_start = time.perf_counter()
        consumer = self.accelerator.current_stream(self.device)
        consumer.wait_stream(self.stream)
        wait_ms = (time.perf_counter() - wait_start) * 1000.0
        batch = self.next_batch
        for tensor in self._device_tensors(batch):
            tensor.record_stream(consumer)
        h2d_ms = self.next_h2d_ms
        self._record_prefetch_profile(batch, h2d_ms=h2d_ms, wait_ms=wait_ms)
        self._preload()
        return batch

    def _preload(self) -> None:
        try:
            batch = next(self.source)
        except StopIteration:
            self.next_batch = None
            self.next_ready = False
            self.next_h2d_ms = 0.0
            return
        start = time.perf_counter()
        devices = set()
        for tensor in self._device_tensors(batch):
            device = str(tensor.device)
            if device not in devices:
                self.stream.wait_stream(self.accelerator.current_stream(tensor.device))
                devices.add(device)
            # Keep source storage live through asynchronous copies, including errors.
            tensor.record_stream(self.stream)
        with self.accelerator.stream(self.stream):
            self.next_batch = self._move_to_device(batch)
        self.next_h2d_ms = (time.perf_counter() - start) * 1000.0
        self.next_ready = True

    def _move_to_device(self, value: Any) -> Any:
        return move_batch_to_device(value, str(self.device))

    def _device_tensors(self, batch: Any) -> Iterator[Any]:
        pending = [batch]
        seen = set()
        while pending:
            value = pending.pop()
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)
            if isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
            elif getattr(value, f"is_{self.device_type}", False):
                yield value

    def _record_prefetch_profile(self, batch: Any, *, h2d_ms: float, wait_ms: float) -> None:
        if not isinstance(batch, dict):
            return
        profile = batch.get("pipeline_profile")
        if not isinstance(profile, dict):
            profile = {}
            batch["pipeline_profile"] = profile
        # Host enqueue overhead, not synchronized device transfer duration.
        profile["device_prefetch_h2d_ms"] = max(0.0, float(h2d_ms))
        profile["device_prefetch_wait_ms"] = max(0.0, float(wait_ms))
        if self.device_type == "cuda":
            profile["cuda_prefetch_h2d_ms"] = profile["device_prefetch_h2d_ms"]
            profile["cuda_prefetch_wait_ms"] = profile["device_prefetch_wait_ms"]


CudaStreamPrefetchIterator = DeviceStreamPrefetchIterator


def maybe_cuda_prefetch_iterator(
    iterator: Iterator[Any],
    *,
    config: Any,
    local_rank: int,
) -> Iterator[Any]:
    return maybe_device_prefetch_iterator(
        iterator,
        config=config,
        local_rank=local_rank,
    )


def maybe_device_prefetch_iterator(
    iterator: Iterator[Any],
    *,
    config: Any,
    local_rank: int,
) -> Iterator[Any]:
    enabled = bool(
        getattr(config, "device_prefetch", False)
        or getattr(config, "cuda_prefetch", False)
    )
    if not enabled:
        return iterator
    try:
        import torch
    except Exception:
        return iterator
    configured = getattr(config, "prefetch_device", None) or getattr(
        config, "cuda_prefetch_device", None
    )
    if configured and str(configured).split(":", 1)[0] == "npu":
        if not npu_is_available(torch):
            return iterator
    device = resolve_torch_device(
        torch, local_rank=max(0, local_rank), requested_device=configured,
    )
    device_type = str(device).split(":", 1)[0]
    accelerator = getattr(torch, device_type, None)
    if device_type == "cpu" or accelerator is None or not accelerator.is_available():
        return iterator
    if local_rank < 0 and not configured:
        device = torch.device(device_type)
    return DeviceStreamPrefetchIterator(torch, iterator, device)


__all__ = [
    "CudaStreamPrefetchIterator",
    "DeviceStreamPrefetchIterator",
    "maybe_cuda_prefetch_iterator",
    "maybe_device_prefetch_iterator",
]

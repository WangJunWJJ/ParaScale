# -*- coding: utf-8 -*-
# @Time : 2026/11/22 下午4:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Stream ordering and allocator ownership without an accelerator dependency."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from parascale.runtime.training.prefetch import CudaStreamPrefetchIterator


class Stream:
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def wait_stream(self, other):
        self.events.append(("wait", self.name, other.name))


class Tensor:
    def __init__(self, name, events, device="cpu"):
        self.name = name
        self.events = events
        self.device = device
        self.is_cuda = device.startswith("cuda")

    def to(self, device, non_blocking=False):
        assert non_blocking
        self.events.append(("move", self.name, device))
        return Tensor(self.name + "_moved", self.events, device)

    def record_stream(self, stream):
        assert self.is_cuda
        self.events.append(("record", self.name, stream.name))


def runtime(events):
    copy = Stream("copy", events)
    current = {
        "cuda:0": Stream("producer0", events),
        "cuda:1": Stream("producer1", events),
    }

    @contextmanager
    def context(stream):
        events.append(("enter", stream.name))
        previous = current["cuda:0"]
        current["cuda:0"] = stream
        try:
            yield
        finally:
            current["cuda:0"] = previous
            events.append(("exit", stream.name))

    cuda = SimpleNamespace(
        Stream=lambda **kwargs: copy,
        current_stream=lambda device: current[str(device)],
        stream=context,
    )
    return SimpleNamespace(cuda=cuda), current


def test_cpu_source_records_nested_device_outputs_before_next_preload():
    events = []
    torch, current = runtime(events)
    tensors = [Tensor(str(index), events) for index in range(3)]

    def batches():
        yield {"x": tensors[0], "nested": [tensors[1], (tensors[2], 7)]}
        events.append(("next_source",))
        yield {"x": Tensor("next", events)}

    iterator = CudaStreamPrefetchIterator(torch, batches(), "cuda:0")
    assert not any(event[0] in {"wait", "record"} for event in events)
    current["cuda:0"] = Stream("consumer", events)
    result = next(iterator)
    wait = events.index(("wait", "consumer", "copy"))
    for index in range(3):
        recorded = events.index(("record", str(index) + "_moved", "consumer"))
        assert wait < recorded < events.index(("next_source",))
    assert result["nested"][1][1] == 7


@pytest.mark.parametrize("source_device", ["cuda:0", "cuda:1"])
def test_cuda_source_waits_and_records_before_transfer(source_device):
    events = []
    torch, _ = runtime(events)
    value = Tensor("input", events, source_device)
    iterator = CudaStreamPrefetchIterator(torch, iter([{"x": value}]), "cuda:0")
    expected_producer = "producer" + source_device[-1]
    wait = events.index(("wait", "copy", expected_producer))
    record = events.index(("record", "input", "copy"))
    enter = events.index(("enter", "copy"))
    assert wait < record < enter
    next(iterator)
    assert (
        "record",
        "input" if source_device == "cuda:0" else "input_moved",
        "producer0",
    ) in events


def test_source_ownership_is_recorded_even_when_transfer_raises():
    events = []
    torch, _ = runtime(events)

    class BrokenTensor(Tensor):
        def to(self, *args, **kwargs):
            raise RuntimeError("transfer failed")

    source = BrokenTensor("input", events, "cuda:1")
    with pytest.raises(RuntimeError, match="transfer failed"):
        CudaStreamPrefetchIterator(torch, iter([source]), "cuda:0")
    assert ("record", "input", "copy") in events


def test_aliased_cuda_tensor_is_recorded_once_per_stream():
    events = []
    torch, _ = runtime(events)
    value = Tensor("input", events, "cuda:0")
    iterator = CudaStreamPrefetchIterator(
        torch, iter([{"a": value, "b": [value, (value,)]}]), "cuda:0"
    )
    next(iterator)
    assert events.count(("record", "input", "copy")) == 1
    assert events.count(("record", "input", "producer0")) == 1


def test_device_prefetch_selects_npu_and_protects_output(monkeypatch):
    from parascale.runtime.training.prefetch import maybe_device_prefetch_iterator

    events = []
    fake, current = runtime(events)
    npu = fake.cuda
    original_current = npu.current_stream
    npu.current_stream = lambda device: original_current(str(device).replace("npu", "cuda"))
    npu.is_available = lambda: True
    npu.device_count = lambda: 2
    fake.npu = npu
    fake.cuda = SimpleNamespace(is_available=lambda: False)
    fake.device = str
    monkeypatch.setitem(sys.modules, "torch", fake)

    class NpuTensor(Tensor):
        def __init__(self, name, events, device="cpu"):
            super().__init__(name, events, device)
            self.is_npu = device.startswith("npu")

        def to(self, device, non_blocking=False):
            assert non_blocking
            return NpuTensor(self.name, self.events, str(device))

        def record_stream(self, stream):
            assert self.is_npu
            self.events.append(("record", self.name, stream.name))

    source = iter([{"x": NpuTensor("x", events)}])
    result = maybe_device_prefetch_iterator(
        source, config=SimpleNamespace(device_prefetch=True), local_rank=0,
    )
    assert result is not source
    batch = next(result)
    assert batch["x"].device == "npu:0"
    assert ("record", "x", "producer0") in events
    assert "device_prefetch_h2d_ms" in batch["pipeline_profile"]
    assert "cuda_prefetch_h2d_ms" not in batch["pipeline_profile"]
    with pytest.raises(StopIteration):
        next(result)


@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_explicit_unavailable_accelerator_bypasses_prefetch(monkeypatch, device):
    from parascale.runtime.training.prefetch import maybe_device_prefetch_iterator

    fake = SimpleNamespace(device=str, cuda=SimpleNamespace(is_available=lambda: False))
    fake.cpu = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake)
    source = iter([1])
    assert maybe_device_prefetch_iterator(
        source, config=SimpleNamespace(device_prefetch=True, prefetch_device=device),
        local_rank=0,
    ) is source


def test_negative_rank_prefetch_preserves_current_device(monkeypatch):
    from parascale.runtime.training import prefetch

    fake = SimpleNamespace(device=str, cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(prefetch, "DeviceStreamPrefetchIterator", lambda torch, source, device: device)
    assert prefetch.maybe_device_prefetch_iterator(
        iter([]), config=SimpleNamespace(device_prefetch=True), local_rank=-1,
    ) == "cuda"

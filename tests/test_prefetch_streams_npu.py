# -*- coding: utf-8 -*-
# @Time : 2026/11/29 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Real NPU stream transfer and consumer correctness; run on one visible NPU."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("source_device", ["cpu", "npu:0"])
def test_npu_prefetch_nested_batches(source_device):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU required")
    from parascale.runtime.training.prefetch import maybe_device_prefetch_iterator

    torch.npu.set_device(0)
    expected = torch.arange(1024, dtype=torch.float32)
    source = iter([
        {"x": (expected + index).to(source_device), "nested": [index]}
        for index in range(16)
    ])
    iterator = maybe_device_prefetch_iterator(
        source, config=SimpleNamespace(device_prefetch=True), local_rank=0,
    )
    assert iterator is not source
    consumer = torch.npu.Stream(device="npu:0")
    for index in range(16):
        with torch.npu.stream(consumer):
            batch = next(iterator)
            assert batch["x"].device.type == "npu"
            output = batch["x"] * 2
        consumer.synchronize()
        torch.testing.assert_close(output.cpu(), (expected + index) * 2, rtol=0, atol=0)
        assert batch["nested"] == [index]
        assert "device_prefetch_h2d_ms" in batch["pipeline_profile"]
    with pytest.raises(StopIteration):
        next(iterator)

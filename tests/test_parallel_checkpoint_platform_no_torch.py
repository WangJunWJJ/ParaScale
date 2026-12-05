# -*- coding: utf-8 -*-
# @Time : 2026/11/30 下午8:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""NPU rank checkpoint admission must not implicitly enable DCP."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("operation", ["save", "load"])
def test_npu_dcp_rejected_before_payload_access(monkeypatch, tmp_path, operation):
    from parascale.parallel import distributed_checkpoint as checkpoint

    dist = SimpleNamespace(
        get_world_size=lambda: 1,
        all_gather_object=lambda output, value: output.__setitem__(
            slice(None), [value]
        ),
    )
    device = SimpleNamespace(type="npu", index=0)
    torch = SimpleNamespace(distributed=dist, device=lambda value: device)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setattr(checkpoint, "_validate_execution", Mock())
    monkeypatch.setattr(checkpoint, "_validate_manifest", Mock())
    trainer = SimpleNamespace(device=device)
    directory = tmp_path / "snapshot"
    if operation == "load":
        directory.mkdir()
        (directory / "manifest.json").write_text('{"schema_version": 6}')
    kwargs = {"step": 0, "checkpoint_format": "dcp"} if operation == "save" else {}
    with pytest.raises(
        RuntimeError, match="NPU stage DCP checkpoint is not yet supported"
    ):
        getattr(checkpoint, f"{operation}_checkpoint")(
            trainer, directory, object(), **kwargs
        )
    assert not (directory / "shared").exists()
    assert not list(directory.glob("rank-*"))


@pytest.mark.parametrize(
    "device,key", [("cpu", "cuda_rng"), ("cuda", "cuda_rng"), ("npu", "npu_rng")]
)
def test_rng_payload_key_binds_accelerator(device, key):
    from parascale.parallel.platform import checkpoint_rng_key

    assert checkpoint_rng_key(SimpleNamespace(type=device)) == key

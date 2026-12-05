# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Streaming file identity shared by training, inference and checkpoint I/O."""

import hashlib
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    """Hash a local file with bounded one-MiB reads, without deserialization."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

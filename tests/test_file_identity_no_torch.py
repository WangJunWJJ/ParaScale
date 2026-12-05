# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""File identity belongs to the dependency-free core, not a model workload."""

import ast
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("content", [b"", b"abc", b"x" * (2 * 1024 * 1024 + 7)], ids=["empty", "small", "multiblock"])
def test_streaming_file_identity(content, tmp_path):
    from parascale.core.files import file_sha256

    path = tmp_path / "payload.bin"
    path.write_bytes(content)
    assert file_sha256(path) == hashlib.sha256(content).hexdigest()
    assert file_sha256(str(path)) == file_sha256(path)


def test_missing_file_is_not_an_empty_identity(tmp_path):
    from parascale.core.files import file_sha256

    with pytest.raises(FileNotFoundError):
        file_sha256(tmp_path / "missing")


def test_checkpoint_and_workload_hashing_share_one_implementation():
    from parascale.checkpoint.manager import _sha256_file
    from parascale.core.files import file_sha256
    from parascale.parallel.distributed_checkpoint import _digest
    from parascale.workloads.causal_lm_assets import file_sha256 as workload_hash

    assert _sha256_file is _digest is workload_hash is file_sha256


def test_core_file_identity_does_not_import_model_or_tensor_stack():
    source = Path(__file__).resolve().parents[1] / "parascale/core/files.py"
    modules = set()
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
    assert modules == {"hashlib", "pathlib"}
    result = subprocess.run(
        [sys.executable, "-c", "import sys; import parascale.core; before=set(sys.modules); "
         "from parascale.core.files import file_sha256; "
         "assert not any(n == 'torch' or n.startswith(('torch.', 'parascale.workloads', "
         "'parascale.parallel', 'transformers')) for n in set(sys.modules)-before)"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("relative", ["workloads/diffusion.py", "runtime/inference/diffusion.py"])
def test_diffusion_file_identity_has_no_causal_lm_dependency(relative):
    source = Path(__file__).resolve().parents[1] / "parascale" / relative
    imports = [node.module for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
               if isinstance(node, ast.ImportFrom)]
    assert "parascale.core.files" in imports
    assert "parascale.workloads.causal_lm_assets" not in imports

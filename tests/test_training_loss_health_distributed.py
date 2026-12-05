# -*- coding: utf-8 -*-
# @Time : 2026/12/2 下午2:18
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Bounded real two-rank loss-health tests (Gloo, or explicit NPU/HCCL)."""

from __future__ import annotations

import copy
import json
import os
import socket
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest


def _worker_env(repo: Path, rank: int):
    inherited = os.environ.get("PYTHONPATH", "")
    pythonpath = str(repo) + (os.pathsep + inherited if inherited else "")
    return dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                OMP_NUM_THREADS="1", PYTHONPATH=pythonpath, PYTHONUNBUFFERED="1",
                USE_LIBUV="0")


@pytest.mark.parametrize("inherited", [None, "", os.pathsep.join([
    "/tmp/parascale-test-deps", "/tmp/hf-overlay",
])])
def test_worker_env_preserves_pythonpath(monkeypatch, tmp_path, inherited):
    if inherited is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", inherited)
    before = dict(os.environ)
    env = _worker_env(tmp_path, 1)
    expected = str(tmp_path) + (os.pathsep + inherited if inherited else "")
    assert env["PYTHONPATH"] == expected
    assert env["RANK"] == env["LOCAL_RANK"] == "1"
    assert env["WORLD_SIZE"] == "2"
    assert dict(os.environ) == before


def _worker(root: Path, rank: int, port: int, accumulation: int, case: str, mode: str):
    import torch
    import torch.distributed as dist

    from parascale.checkpoint import CheckpointManager
    from parascale.config import ParaScaleConfig
    from parascale.runtime.backends.devices import current_accelerator
    from parascale.runtime.training import TrainEngine

    torch.set_num_threads(1)
    if mode == "npu":
        import torch_npu  # noqa: F401

        assert torch.npu.is_available() and torch.npu.device_count() == 2
        assert current_accelerator(torch) == "npu"
        torch.npu.set_device(rank)
    else:
        assert current_accelerator(torch) == "cpu", "Gloo test requires CPU execution"
    device = torch.device(f"npu:{rank}" if mode == "npu" else "cpu")
    dist.init_process_group(
        "hccl" if mode == "npu" else "gloo",
        init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2,
        timeout=timedelta(seconds=60 if mode == "npu" else 30),
    )
    try:
        torch.manual_seed(42)
        model = torch.nn.Linear(3, 2).to(device)
        initial = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        initial_optimizer = copy.deepcopy(optimizer.state_dict())
        initial_scheduler = copy.deepcopy(scheduler.state_dict())
        engine = TrainEngine(ParaScaleConfig(
            training_backend="native_ddp", precision="fp32",
            gradient_accumulation_steps=accumulation,
        ))

        def batch_for(peer, micro):
            return torch.tensor(
                [[1.0 + peer, 0.5, micro + 1.0], [-0.5, 1.0, peer + micro]],
                device=device,
            )

        def ce(output):
            return torch.nn.functional.cross_entropy(
                output, torch.tensor([0, 1], device=device),
            )

        # A single-device oracle averages both ranks and all microbatches.
        reference = copy.deepcopy(model)
        reference_loss = sum(
            ce(reference(batch_for(peer, micro)))
            for peer in range(2) for micro in range(accumulation)
        ) / (2 * accumulation)
        reference_loss.backward()
        expected_gradients = [p.grad.detach().clone() for p in reference.parameters()]
        torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.9).step()
        calls, losses_finite, derivatives_finite = [], [], []
        partial_gradient_seen = False

        def objective(output, batch):
            nonlocal partial_gradient_seen
            micro = len(calls)
            if micro:
                partial_gradient_seen = all(
                    p.grad is not None and bool(torch.isfinite(p.grad).all())
                    for p in model.parameters()
                ) and any(bool(p.grad.ne(0).any()) for p in model.parameters())
            loss = ce(output)
            if rank == 1 and micro == accumulation - 1 and case != "finite":
                loss = loss + output.new_tensor(float(case))
            # Differentiate only the logits: prove the injected loss has finite
            # derivatives without invoking model/DDP backward ahead of the guard.
            derivative, = torch.autograd.grad(loss, output, retain_graph=True)
            derivatives_finite.append(bool(torch.isfinite(derivative).all()))
            losses_finite.append(bool(torch.isfinite(loss)))
            calls.append(micro)
            return loss

        error = None
        try:
            engine.fit(
                [batch_for(rank, micro) for micro in range(accumulation)],
                max_steps=1, model=model, optimizer=optimizer, scheduler=scheduler,
                loss_fn=objective, checkpoint_manager=CheckpointManager(root / "checkpoints"),
                checkpoint_interval=1,
            )
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        assert engine.training_backend.name == "native_ddp"
        assert isinstance(engine.training_backend.model, torch.nn.parallel.DistributedDataParallel)
        assert next(engine.training_backend.model.parameters()).device == device
        gradients_match = weights_match = False
        if case == "finite" and error is None:
            for parameter, expected, gradient in zip(
                model.parameters(), reference.parameters(), expected_gradients,
            ):
                actual_gradient = optimizer.state[parameter]["momentum_buffer"]
                assert bool(torch.isfinite(actual_gradient).all())
                assert bool(torch.isfinite(parameter).all())
                torch.testing.assert_close(actual_gradient, gradient, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(parameter, expected, atol=1e-6, rtol=1e-5)
            gradients_match = weights_match = True
        result = {
            "rank": rank, "backend": dist.get_backend(), "device": str(device),
            "error": error, "microbatches": calls,
            "losses_finite": losses_finite, "derivatives_finite": derivatives_finite,
            "partial_gradient_seen": partial_gradient_seen,
            "global_step": engine.state.global_step,
            "history_count": len(engine.state.metrics_history),
            "weights_unchanged": all(torch.equal(initial[k], v) for k, v in model.state_dict().items()),
            "optimizer_unchanged": not optimizer.state and optimizer.state_dict() == initial_optimizer,
            "scheduler_unchanged": scheduler.state_dict() == initial_scheduler,
            "scheduler_epoch_delta": scheduler.last_epoch - initial_scheduler["last_epoch"],
            "gradients_match": gradients_match, "weights_match": weights_match,
        }
        (root / f"rank-{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("accumulation", [1, 2], ids=["normal", "accum2"])
@pytest.mark.parametrize("case", ["finite", "inf", "nan"])
def test_two_rank_loss_health(tmp_path, accumulation, case):
    torch = pytest.importorskip("torch")
    mode = "npu" if os.environ.get("PARASCALE_TEST_LOSS_HEALTH_NPU") == "1" else "cpu"
    from parascale.runtime.backends.devices import current_accelerator

    if mode == "npu":
        # Opt-in misconfiguration is a failure, never a CPU fallback or skip.
        import torch_npu  # noqa: F401

        assert torch.npu.is_available() and torch.npu.device_count() == 2
        assert current_accelerator(torch) == "npu"
    else:
        if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
            pytest.skip("Real CPU Gloo is unavailable")
        if current_accelerator(torch) != "cpu":
            pytest.skip("CPU Gloo requires no visible accelerator; NPU mode needs explicit opt-in")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    repo = Path(__file__).resolve().parents[1]
    processes, logs = [], []
    timeout = 180 if mode == "npu" else 60
    deadline = time.monotonic() + timeout
    try:
        for rank in range(2):
            log = (tmp_path / f"rank-{rank}.log").open("w", encoding="utf-8")
            logs.append(log)
            env = _worker_env(repo, rank)
            processes.append(subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                 str(tmp_path), str(rank), str(port), str(accumulation), case, mode],
                cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
            ))
        for process in processes:
            process.wait(timeout=max(0.01, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        pytest.fail(f"Two-rank {mode} loss-health test exceeded {timeout}s; owned workers killed/reaped")
    finally:
        # Workers spawn no descendants; kill only Popen handles owned by this test.
        for process in processes:
            if process.poll() is None:
                process.kill()
        for process in processes:
            process.wait(timeout=10)
        for log in logs:
            log.close()
    diagnostics = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in tmp_path.glob("*.log")
    )
    assert all(process.returncode == 0 for process in processes), diagnostics
    results = [json.loads((tmp_path / f"rank-{rank}.json").read_text(encoding="utf-8")) for rank in range(2)]
    for result in results:
        assert result["backend"] == ("hccl" if mode == "npu" else "gloo")
        assert result["microbatches"] == list(range(accumulation)), result
        assert all(result["derivatives_finite"]), result
        assert result["losses_finite"] == [True] * (accumulation - 1) + [case == "finite" or result["rank"] == 0]
        if accumulation == 2:
            assert result["partial_gradient_seen"], result
        if case == "finite":
            assert result["error"] is None, result
            assert result["global_step"] == result["history_count"] == 1
            assert result["scheduler_epoch_delta"] == 1
            assert result["gradients_match"] and result["weights_match"]
            assert not result["weights_unchanged"] and not result["optimizer_unchanged"]
        else:
            assert result["error"] and result["error"]["type"] == "FloatingPointError", result
            assert "finite" in result["error"]["message"].lower(), result
            assert result["global_step"] == result["history_count"] == 0, result
            assert result["weights_unchanged"] and result["optimizer_unchanged"], result
            assert result["scheduler_unchanged"], result
    checkpoint_files = [p for p in (tmp_path / "checkpoints").rglob("*") if p.is_file()]
    assert bool(checkpoint_files) == (case == "finite"), checkpoint_files


if __name__ == "__main__":
    assert sys.argv[1] == "--worker"
    _worker(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
            int(sys.argv[5]), sys.argv[6], sys.argv[7])

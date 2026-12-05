# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Warm measured-loop timing contracts independent of accelerator hardware."""

from types import SimpleNamespace

import pytest

from parascale.runtime.inference import runner as runtime


@pytest.mark.parametrize("generation", [False, True])
@pytest.mark.parametrize("warmup_steps", [0, 1])
def test_measured_wall_includes_complete_loop_and_final_sync(
    monkeypatch, generation, warmup_steps
):
    now = [0.0]
    events = []
    monkeypatch.setattr(runtime.time, "perf_counter", lambda: now[0])

    def spend(name, seconds, value=None):
        events.append(name)
        now[0] += seconds
        return value

    class Batch:
        def to(self, device, non_blocking=False):
            assert device == "test:0" and non_blocking
            return spend("transfer", 3, self)

    def batches():
        for _ in range(warmup_steps + 2):
            yield spend("iterator", 1, Batch())
        spend("exhaustion", 7)

    adapter = SimpleNamespace(
        prepare_batch=lambda batch: spend("preparation", 2, batch),
        predict=lambda model, batch: spend("prediction", 4, batch),
        postprocess=lambda output: spend("postprocess", 5, output),
        metric_counts=lambda batch: {"requests": 2},
    )
    if generation:
        adapter.output_metric_counts = lambda output: {
            "requests": 2, "prompt_tokens": 10, "generated_tokens": 6,
        }
    accelerator = SimpleNamespace(synchronize=lambda: spend("sync", 0.5))
    model = SimpleNamespace(to=lambda device: spend("setup", 100))
    result = runtime.InferenceRunner(
        model, "test", device="test:0", task_adapter=adapter,
        memory_getter=lambda: accelerator,
    ).run(batches(), warmup_steps=warmup_steps,
          on_output=lambda output: spend("callback", 6))

    # Each measured batch costs 21 seconds plus two half-second syncs.
    wall = 2 * 22 + 7 + 0.5
    assert result["timing"]["measured_wall_seconds"] == pytest.approx(wall)
    scope = result["timing"]["measured_wall_scope"]
    for term in ("iterator", "preparation", "transfer", "prediction", "postprocess",
                 "callback", "final synchronization", "excludes setup and warmup"):
        assert term in scope
    assert events[-3:] == ["callback", "exhaustion", "sync"]
    metrics = result["metrics"]
    assert metrics["end_to_end_requests_per_second"] == pytest.approx(4 / wall)
    assert metrics["requests_per_second"] == pytest.approx(4 / 19)
    if generation:
        assert metrics["end_to_end_generated_tokens_per_second"] == pytest.approx(12 / wall)
        assert metrics["generated_tokens_per_second"] == pytest.approx(12 / 19)
    else:
        assert "end_to_end_generated_tokens_per_second" not in metrics


@pytest.mark.parametrize("task", ["vision_detection", "causal_lm_generation"])
@pytest.mark.parametrize("warmup_policy", ["consume", "replay_first"])
def test_empty_measured_window_has_zero_throughput(monkeypatch, task, warmup_policy):
    monkeypatch.setattr(runtime.time, "perf_counter", lambda: 0.0)
    synchronizations = []
    accelerator = SimpleNamespace(synchronize=lambda: synchronizations.append(True))
    result = runtime.InferenceRunner(
        SimpleNamespace(), task, memory_getter=lambda: accelerator,
    ).run([], warmup_policy=warmup_policy)
    assert synchronizations == [True]  # Setup only; no measured work to drain.
    assert result["timing"]["measured_wall_seconds"] == 0
    assert result["measurement_window"]["measured_batches"] == 0
    assert result["metrics"]["requests_per_second"] == 0
    assert result["metrics"]["end_to_end_requests_per_second"] == 0
    if task == "causal_lm_generation":
        assert result["metrics"]["end_to_end_generated_tokens_per_second"] == 0


@pytest.mark.parametrize("requests", [0, 2])
def test_final_sync_includes_callback_queued_work_even_with_zero_requests(monkeypatch, requests):
    clock = SimpleNamespace(elapsed=0.0, pending=0.0)
    events = []
    monkeypatch.setattr(runtime.time, "perf_counter", lambda: clock.elapsed)

    def synchronize():
        events.append("sync")
        clock.elapsed += clock.pending
        clock.pending = 0.0

    def predict(model, batch):
        clock.pending += 2.0
        return batch

    def callback(output):
        events.append("callback")
        clock.elapsed += 3.0
        clock.pending += 5.0

    adapter = SimpleNamespace(
        prepare_batch=lambda batch: batch,
        predict=predict,
        postprocess=lambda output: output,
        metric_counts=lambda batch: {"requests": requests},
    )
    accelerator = SimpleNamespace(synchronize=synchronize)
    result = runtime.InferenceRunner(
        SimpleNamespace(), "queued", task_adapter=adapter,
        memory_getter=lambda: accelerator,
    ).run([None], warmup_steps=0, on_output=callback)
    assert events == ["sync", "sync", "sync", "callback", "sync"]
    assert clock.pending == 0.0
    assert result["measurement_window"]["measured_batches"] == 1
    assert result["timing"]["measured_wall_seconds"] == 10.0
    assert result["metrics"]["end_to_end_requests_per_second"] == requests / 10.0
    assert result["metrics"]["latency_ms_total"] == 2000.0

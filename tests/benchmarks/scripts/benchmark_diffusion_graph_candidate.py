# -*- coding: utf-8 -*-
# @Time : 2026/11/25 下午4:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Three paired real-model repeats for a test-only CUDA Graph candidate."""

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    import torch

    from tests.benchmarks.scripts.benchmark_diffusion_inference import (
        compare_images,
        configuration,
        native_run,
    )
    from tests.benchmarks.scripts.diffusion_cuda_graph import GraphedUNet

    if torch.__version__.split("+")[0] != "2.9.1":
        raise RuntimeError("Candidate qualification requires Torch 2.9.1")
    args.requests, args.height, args.width, args.steps, args.batch_size = (
        8,
        512,
        512,
        30,
        1,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    rows, comparisons, ratios = [], [], []
    for repeat in range(3):
        pair = {}
        order = (
            ("native-eager", "cuda-graph")
            if repeat % 2 == 0
            else ("cuda-graph", "native-eager")
        )
        for mode in order:
            gc.collect()
            torch.cuda.empty_cache()
            directory = args.output.resolve() / f"r{repeat}-{mode}"
            payload = native_run(
                configuration(args, "native-eager", directory),
                unet_transform=GraphedUNet if mode == "cuda-graph" else None,
            )
            row = {
                "mode": mode,
                "repeat": repeat,
                "images": payload["metrics"]["images"],
                "manifest": payload["output_stream"]["path"],
                "payload": payload,
            }
            rows.append(row)
            pair[mode] = row
            (args.output / "progress.json").write_text(
                json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8"
            )
            print(
                f"repeat={repeat} mode={mode} images/s={payload['metrics']['images_per_second']:.5f}",
                flush=True,
            )
        baseline, candidate = pair["native-eager"], pair["cuda-graph"]
        if baseline["payload"]["execution"] != candidate["payload"]["execution"]:
            raise ValueError("Changed model or input assets")
        comparison = compare_images(baseline, candidate, exact=True)
        comparisons.append(comparison)
        ratios.append(
            candidate["payload"]["metrics"]["images_per_second"]
            / baseline["payload"]["metrics"]["images_per_second"]
        )
        fidelity = all(item["passed"] for item in comparisons)
        report = {
            "scope": "test-only CUDA Graph candidate; not product integration or semantic quality",
            "status": "fidelity_failed"
            if not fidelity
            else "incomplete"
            if repeat < 2
            else "passed"
            if statistics.median(ratios) >= 1.10
            else "performance_failed",
            "ratios": ratios,
            "median_speedup": statistics.median(ratios),
            "comparisons": comparisons,
            "runs": rows,
        }
        (args.output / "comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        if not fidelity:
            return 1
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

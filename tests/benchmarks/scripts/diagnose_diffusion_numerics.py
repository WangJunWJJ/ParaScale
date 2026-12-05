# -*- coding: utf-8 -*-
# @Time : 2026/11/25 下午4:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Trace eager/compiled SD denoising; instrumentation is not a speed benchmark."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def compare_traces(left, right):
    """Compare finite, matching step-major latent arrays without relaxing gates."""
    import numpy as np

    if left.shape != right.shape or left.ndim < 2 or not len(left):
        raise ValueError("Invalid trace shape or empty trajectory")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Non-finite trajectory")
    steps = []
    for index, (a, b) in enumerate(zip(left, right)):
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        steps.append(
            {
                "step": index,
                "max_absolute_error": float(delta.max()),
                "mean_absolute_error": float(delta.mean()),
                "reference_rms": float(np.sqrt(np.mean(a.astype(np.float64) ** 2))),
            }
        )
    return {
        "first_nonidentical_step": next(
            (row["step"] for row in steps if row["max_absolute_error"]), None
        ),
        "steps": steps,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--candidate", choices=("max-autotune", "cuda-graph"), default="max-autotune"
    )
    args = parser.parse_args(argv)
    import numpy as np
    import torch
    from PIL import Image

    from parascale.workloads.diffusion import load_diffusion_pipeline
    from parascale.workloads.specs.diffusion import DiffusionInferenceSpec
    from tests.benchmarks.scripts.benchmark_diffusion_inference import (
        image_pair_metrics,
    )

    prompts = [
        json.loads(line)["prompt"]
        for line in args.prompts.read_text(encoding="utf-8").splitlines()
    ]
    if len(prompts) != 8:
        raise ValueError("Expected the original eight benchmark prompts")
    output = args.output.resolve()
    if args.model.resolve().is_relative_to(
        output
    ) or args.prompts.resolve().is_relative_to(output):
        raise ValueError("Inputs must be outside the diagnostic output")
    output.mkdir(parents=True, exist_ok=False)
    traces, times, images, safety, metadata = {}, {}, {}, {}, {}
    for mode in ("off", args.candidate):
        config = {
            "model": {"pretrained_model_name_or_path": str(args.model.resolve())},
            "data": {"type": "prompts_jsonl", "path": str(args.prompts.resolve())},
            "runtime": {"device": "cuda:0", "run_dir": str(output / mode)},
            "inference": {
                "workload": "diffusion",
                "output_dir": str(output / mode / "images"),
                "precision": "fp16",
                "compile_mode": "off" if mode == "cuda-graph" else mode,
                "height": 512,
                "width": 512,
                "num_inference_steps": 30,
            },
        }
        pipeline, metadata[mode] = load_diffusion_pipeline(
            DiffusionInferenceSpec.from_config(config)
        )
        pipeline.set_progress_bar_config(disable=True)
        if mode == "cuda-graph":
            from tests.benchmarks.scripts.diffusion_cuda_graph import GraphedUNet

            pipeline.unet = GraphedUNet(pipeline.unet)
        try:

            def generate(prompt, seed, callback=None):
                return pipeline(
                    prompt=[prompt],
                    negative_prompt=[""],
                    height=512,
                    width=512,
                    num_inference_steps=30,
                    guidance_scale=7.5,
                    generator=[torch.Generator(device="cpu").manual_seed(seed)],
                    output_type="np",
                    callback_on_step_end=callback,
                    callback_on_step_end_tensor_inputs=["latents"],
                )

            with torch.inference_mode():
                generate(prompts[0], 42)
                for repeat in range(2):
                    key = f"{mode}-{repeat}"
                    states, timesteps = [], []

                    def capture(pipe, step, timestep, kwargs):
                        states.append(
                            kwargs["latents"].detach().float().cpu().numpy().copy()
                        )
                        timesteps.append(float(timestep))
                        return kwargs

                    result = generate(prompts[4], 46, capture)
                    traces[key] = np.stack(states)
                    times[key] = timesteps
                    if not np.isfinite(result.images).all():
                        raise ValueError("Non-finite generated image")
                    safety[key] = result.nsfw_content_detected
                    path = output / f"{key}.png"
                    Image.fromarray(
                        (result.images[0] * 255).round().astype("uint8")
                    ).save(path)
                    images[key] = path
                    np.savez_compressed(
                        output / f"{key}.npz", latents=traces[key], timesteps=timesteps
                    )
                    print(f"completed {key} steps={len(states)}", flush=True)
        finally:
            pipeline = None
            gc.collect()
            torch.cuda.empty_cache()
    pairs = [
        ("off-0", "off-1"),
        (f"{args.candidate}-0", f"{args.candidate}-1"),
        ("off-0", f"{args.candidate}-0"),
    ]
    comparisons = {}
    for left, right in pairs:
        if times[left] != times[right] or safety[left] != safety[right]:
            raise ValueError("Changed timesteps or safety decisions")
        comparisons[f"{left}_vs_{right}"] = {
            "latent": compare_traces(traces[left], traces[right]),
            "image": image_pair_metrics(images[left], images[right]),
        }
    report = {
        "candidate": args.candidate,
        "kernel_backends_env": {
            name: os.environ.get(name)
            for name in (
                "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS",
                "TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS",
            )
        },
        "emulate_precision_casts_env": os.environ.get(
            "TORCHINDUCTOR_EMULATE_PRECISION_CASTS", "0"
        ),
        "scope": "instrumented numerical diagnosis, not performance",
        "prompt": prompts[4],
        "seed": 46,
        "safety": safety,
        "metadata": metadata,
        "comparisons": comparisons,
    }
    (output / "diagnosis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

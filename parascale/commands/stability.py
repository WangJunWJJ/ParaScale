# -*- coding: utf-8 -*-
# @Time : 2026/6/22 下午7:17
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Long-window stability benchmark workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping

from parascale.commands.benchmark_common import (
    add_pipeline_cache_arguments,
    benchmark_payload_failed,
)
from parascale.commands.common import emit_json, load_config_file
from parascale.commands.errors import EXIT_BENCHMARK
from parascale.commands.launcher import (
    benchmark_matrix_env,
    run_matrix_command,
    run_matrix_command_until_checkpoint,
    train_matrix_command,
)
from parascale.commands.scenario import (
    apply_pipeline_cache_args,
    benchmark_matrix_scenario_config,
    build_matrix_config,
    section,
)
from parascale.commands.stability_report import (
    build_restart_validation,
    build_resume_continuity,
    collect_stability_results,
    write_stability_markdown,
)
from parascale.commands.stability_resume import (
    append_stability_resume_command,
    can_run_resume_phase,
    run_stability_resume_phase,
    skipped_resume_result,
)


def register_stability_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "benchmark-stability",
        help="Run long-window stability and resume stress benchmarks.",
    )
    parser.add_argument(
        "--scenario",
        required=True,
        choices=[
            "clip-datacomp-golden",
            "vlm-lora-golden",
            "vlm-lora-real",
            "yolo-world-large",
        ],
        help="Validated stability scenario to execute.",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=[
            "native_ddp",
            "fsdp",
            "deepspeed",
            "deepspeed_zero2",
            "deepspeed_zero3",
        ],
        help="Backends to run.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["s", "m", "l", "x"],
        help="YOLO-World variants for yolo-world-large.",
    )
    parser.add_argument("--base-config", help="Override scenario base config.")
    parser.add_argument("--run-id", help="Override single-run id.")
    parser.add_argument("--output-dir", help="Directory for stability files.")
    parser.add_argument("--summary", help="Path to write stability summary.")
    parser.add_argument("--markdown", help="Path to write Markdown report.")
    parser.add_argument(
        "--output", help="Optional path to write the command payload JSON."
    )
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--nproc-per-node", type=int, default=2)
    parser.add_argument("--master-port", type=int, default=29810)
    parser.add_argument("--dataloader-workers", type=int)
    parser.add_argument(
        "--dataloader-workers-sweep",
        nargs="+",
        type=int,
        help="Run stability windows for each dataloader worker count.",
    )
    parser.add_argument(
        "--persistent-workers-sweep",
        nargs="+",
        help="Run stability windows for persistent_workers true/false values.",
    )
    parser.add_argument(
        "--prefetch-factor-sweep",
        nargs="+",
        type=int,
        help="Run stability windows for dataloader prefetch factors.",
    )
    parser.add_argument(
        "--pin-memory-sweep",
        nargs="+",
        help="Run stability windows for pin_memory true/false values.",
    )
    add_pipeline_cache_arguments(parser)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument(
        "--resume-stress",
        action="store_true",
        help="Run an initial train phase, then restart a fresh launcher from checkpoint.",
    )
    parser.add_argument(
        "--kill-step",
        type=int,
        help="Checkpoint step used as the simulated kill/restart boundary.",
    )
    parser.add_argument(
        "--kill-restart",
        action="store_true",
        help=(
            "SIGKILL the launcher process group after kill-step checkpoint "
            "validates, then resume with a fresh launcher."
        ),
    )
    parser.add_argument(
        "--kill-timeout-seconds",
        type=float,
        default=3600.0,
        help="Maximum time to wait for the kill-step checkpoint.",
    )
    parser.add_argument(
        "--resume-steps",
        type=int,
        help="Number of steps to run after restart. Defaults to max_steps-kill_step.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate configs and commands without launching training.",
    )
    parser.set_defaults(func=cmd_benchmark_stability)


def cmd_benchmark_stability(args: argparse.Namespace) -> int:
    payload = run_benchmark_stability_from_args(args)
    emit_json(payload, args.output)
    return EXIT_BENCHMARK if benchmark_payload_failed(payload) else 0


def run_benchmark_stability_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    if bool(getattr(args, "kill_restart", False)) and not bool(args.resume_stress):
        raise ValueError("--kill-restart requires --resume-stress.")
    scenario = str(args.scenario)
    scenario_config = benchmark_matrix_scenario_config(scenario, args)
    output_dir = Path(args.output_dir or "runs/benchmarks/stability")
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = Path(args.markdown or output_dir / "stability_report.md")
    summary_path = Path(args.summary or output_dir / "summary.json")
    default_backends = ["native_ddp"]
    if scenario == "vlm-lora-real":
        default_backends = ["deepspeed_zero2", "fsdp"]
    backends = list(args.backends or default_backends)
    workers_values = stability_workers(args, scenario=scenario)
    dataloader_sweeps = stability_dataloader_sweeps(args)
    env = benchmark_matrix_env()
    commands: list[Dict[str, Any]] = []
    results: list[Dict[str, Any]] = []
    for run_spec in scenario_config["runs"]:
        for workers in workers_values:
            for dataloader_options in dataloader_sweeps:
                suffix = stability_dataloader_suffix(workers, dataloader_options)
                for backend in backends:
                    run_id = f"{run_spec['run_id']}_{suffix}_{backend}"
                    config_path = output_dir / f"{run_id}.config.json"
                    result_path = output_dir / f"{run_id}.json"
                    error_path = output_dir / f"{run_id}.error.json"
                    log_path = output_dir / f"{run_id}.log"
                    config_data = build_matrix_config(
                        scenario=scenario,
                        base_config=load_config_file(scenario_config["base_config"]),
                        run_spec={**run_spec, "run_id": run_id},
                        backend=backend,
                        output_dir=output_dir,
                        max_steps=args.max_steps,
                        warmup_steps=args.warmup_steps,
                        batch_size=args.batch_size,
                        num_samples=args.num_samples,
                    )
                    apply_stability_config(
                        config_data, args, workers, dataloader_options
                    )
                    config_path.write_text(
                        json.dumps(config_data, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    command = train_matrix_command(
                        backend=backend,
                        config_path=config_path,
                        result_path=result_path,
                        nproc_per_node=args.nproc_per_node,
                        master_port=int(args.master_port) + len(commands),
                    )
                    commands.append(
                        {
                            "run_id": run_id,
                            "phase": "train",
                            "backend": backend,
                            "dataloader_workers": workers,
                            "dataloader_options": dict(dataloader_options),
                            "config": str(config_path),
                            "output": str(result_path),
                            "log": str(log_path),
                            "command": command,
                            "interruption_mode": (
                                "sigkill_after_checkpoint"
                                if bool(getattr(args, "kill_restart", False))
                                else "graceful_checkpoint_boundary"
                                if bool(args.resume_stress)
                                else "none"
                            ),
                        }
                    )
                    if args.dry_run:
                        if bool(args.resume_stress):
                            append_stability_resume_command(
                                args=args,
                                commands=commands,
                                output_dir=output_dir,
                                run_id=run_id,
                                backend=backend,
                                workers=workers,
                                dataloader_options=dataloader_options,
                                config_data=config_data,
                                checkpoint_step=int(
                                    args.kill_step or max(1, int(args.max_steps) // 2)
                                ),
                            )
                        continue
                    if bool(getattr(args, "kill_restart", False)):
                        checkpoint_step = int(
                            args.kill_step or max(1, int(args.max_steps) // 2)
                        )
                        checkpoint_root = Path(
                            str(section(config_data, "training")["checkpoint_dir"])
                        )
                        result = run_matrix_command_until_checkpoint(
                            command,
                            env=env,
                            backend=backend,
                            run_id=run_id,
                            error_path=error_path,
                            log_path=log_path,
                            checkpoint_root=checkpoint_root,
                            checkpoint_step=checkpoint_step,
                            timeout_seconds=float(args.kill_timeout_seconds),
                        )
                    else:
                        result = run_matrix_command(
                            command,
                            env=env,
                            backend=backend,
                            run_id=run_id,
                            error_path=error_path,
                            log_path=log_path,
                        )
                    results.append(result)
                    if bool(args.resume_stress) and can_run_resume_phase(result):
                        results.extend(
                            run_stability_resume_phase(
                                args=args,
                                env=env,
                                commands=commands,
                                output_dir=output_dir,
                                run_id=run_id,
                                backend=backend,
                                workers=workers,
                                dataloader_options=dataloader_options,
                                config_data=config_data,
                                checkpoint_step=int(
                                    args.kill_step or max(1, int(args.max_steps) // 2)
                                ),
                            )
                        )
                    elif bool(args.resume_stress):
                        results.append(
                            skipped_resume_result(
                                run_id=run_id,
                                backend=backend,
                                training_result=result,
                            )
                        )
    stability_rows = collect_stability_results(
        output_dir, warmup_steps=int(args.warmup_steps or 0)
    )
    payload: Dict[str, Any] = {
        "mode": "benchmark_stability",
        "dry_run": bool(args.dry_run),
        "scenario": scenario,
        "interruption_mode": (
            "sigkill_after_checkpoint"
            if bool(getattr(args, "kill_restart", False))
            else "graceful_checkpoint_boundary"
            if bool(args.resume_stress)
            else "none"
        ),
        "output_dir": str(output_dir),
        "summary": str(summary_path),
        "markdown": str(markdown_path),
        "commands": commands,
        "results": results,
        "stability": stability_rows,
        "resume_continuity": build_resume_continuity(stability_rows),
        "restart_validation": build_restart_validation(results, stability_rows),
    }
    if not args.dry_run:
        summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_stability_markdown(payload, markdown_path)
    return payload


def stability_workers(
    args: argparse.Namespace, *, scenario: str | None = None
) -> list[int]:
    values = getattr(args, "dataloader_workers_sweep", None)
    if values:
        return sorted({max(0, int(value)) for value in values})
    configured = getattr(args, "dataloader_workers", None)
    if configured is not None:
        return [max(0, int(configured))]
    if scenario in {"clip-datacomp-golden", "vlm-lora-golden"}:
        return [4]
    return [0]


def bool_sweep(values: Any, default: bool | None = None) -> list[bool | None]:
    if not values:
        return [default]
    normalized = []
    for value in values:
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            normalized.append(True)
        elif text in {"0", "false", "no", "n", "off"}:
            normalized.append(False)
        else:
            raise ValueError(f"Invalid boolean sweep value: {value}")
    return sorted(set(normalized), key=lambda item: str(item))


def stability_dataloader_sweeps(args: argparse.Namespace) -> list[Dict[str, Any]]:
    persistent_values = bool_sweep(
        getattr(args, "persistent_workers_sweep", None), default=None
    )
    prefetch_values = getattr(args, "prefetch_factor_sweep", None) or [None]
    pin_values = bool_sweep(getattr(args, "pin_memory_sweep", None), default=None)
    sweeps: list[Dict[str, Any]] = []
    for persistent in persistent_values:
        for prefetch in prefetch_values:
            for pin_memory in pin_values:
                options: Dict[str, Any] = {}
                if persistent is not None:
                    options["persistent_workers"] = bool(persistent)
                if prefetch is not None:
                    options["prefetch_factor"] = int(prefetch)
                if pin_memory is not None:
                    options["pin_memory"] = bool(pin_memory)
                sweeps.append(options)
    return sweeps or [{}]


def stability_dataloader_suffix(
    workers: int, dataloader_options: Mapping[str, Any]
) -> str:
    parts = [f"w{workers}"]
    if "persistent_workers" in dataloader_options:
        parts.append(f"pw{int(bool(dataloader_options['persistent_workers']))}")
    if "prefetch_factor" in dataloader_options:
        parts.append(f"pf{int(dataloader_options['prefetch_factor'])}")
    if "pin_memory" in dataloader_options:
        parts.append(f"pin{int(bool(dataloader_options['pin_memory']))}")
    return "_".join(parts)


def apply_stability_config(
    config_data: Dict[str, Any],
    args: argparse.Namespace,
    workers: int,
    dataloader_options: Mapping[str, Any] | None = None,
) -> None:
    parascale = section(config_data, "parascale")
    training = section(config_data, "training")
    data = section(config_data, "data")
    parascale["dataloader_num_workers"] = int(workers)
    data["num_workers"] = int(workers)
    dataloader_options = dict(dataloader_options or {})
    if "persistent_workers" in dataloader_options:
        value = bool(dataloader_options["persistent_workers"])
        parascale["dataloader_persistent_workers"] = value
        data["persistent_workers"] = value
    if "prefetch_factor" in dataloader_options:
        value = int(dataloader_options["prefetch_factor"])
        parascale["dataloader_prefetch_factor"] = value
        data["prefetch_factor"] = value
    if "pin_memory" in dataloader_options:
        value = bool(dataloader_options["pin_memory"])
        parascale["dataloader_pin_memory"] = value
        data["pin_memory"] = value
    if bool(getattr(args, "pipeline_cache", False)):
        parascale["pipeline_cache"] = True
        data["pipeline_cache"] = True
    apply_pipeline_cache_args(config_data, args)
    if bool(getattr(args, "prompt_template_cache", False)):
        parascale["prompt_template_cache"] = True
        data["prompt_template_cache"] = True
    if bool(getattr(args, "preprocess_in_workers", False)):
        parascale["preprocess_in_workers"] = True
        data["preprocess_in_workers"] = True
    if workers <= 0:
        parascale["dataloader_persistent_workers"] = False
        data["persistent_workers"] = False
    if args.checkpoint_interval is not None:
        parascale["checkpoint_save_interval"] = int(args.checkpoint_interval)
        training["checkpoint_interval"] = int(args.checkpoint_interval)
    if bool(getattr(args, "kill_restart", False)):
        kill_step = int(args.kill_step or max(1, int(args.max_steps) // 2))
        parascale["checkpoint_save_interval"] = kill_step
        training["checkpoint_interval"] = kill_step
    training["skip_final_checkpoint"] = False
    if args.resume_stress and not bool(getattr(args, "kill_restart", False)):
        kill_step = int(args.kill_step or max(1, int(args.max_steps) // 2))
        training["max_steps"] = kill_step
        training["benchmark_steps"] = kill_step

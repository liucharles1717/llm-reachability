#!/usr/bin/env python3
"""Run a layer x seed x {raw, orthogonal} grid sequentially on one local GPU.

For machines without SLURM. On Cannon, use the job-array harness in cluster/
instead, which runs tasks in parallel. Progress is written to
<output-root>/queue_status.json, and finished runs are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_status(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("results/full"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--direction-method",
        choices=("contrastive", "preference-probe", "reward-probe"),
        default="contrastive",
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[12, 6, 18])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--num-direction-pairs", type=int, default=256)
    parser.add_argument("--num-eval-prompts", type=int, default=100)
    parser.add_argument(
        "--eval-dataset",
        choices=("hh-harmless", "beavertails"),
        default="hh-harmless",
    )
    parser.add_argument("--coefficients", default="-2,-1,0,1,2")
    parser.add_argument("--coefficient-units", choices=("absolute", "relative"), default="absolute")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    args.output_root.mkdir(parents=True, exist_ok=True)
    status_path = args.output_root / "queue_status.json"
    jobs = [
        {"layer": layer, "seed": seed, "orthogonalize": orthogonalize}
        for seed in args.seeds
        for layer in args.layers
        for orthogonalize in (False, True)
    ]
    status = {
        "state": "running",
        "started_at": now(),
        "updated_at": now(),
        "current_job": None,
        "completed": [],
        "pending": jobs,
        "failed": [],
    }
    write_status(status_path, status)

    for index, job in enumerate(jobs):
        method = "orthogonal" if job["orthogonalize"] else "raw"
        name = f"seed-{job['seed']}_layer-{job['layer']}_{method}"
        output_dir = args.output_root / name
        if (output_dir / "summary.json").exists():
            status["completed"].append({**job, "name": name, "skipped": True})
            status["pending"] = jobs[index + 1 :]
            status["updated_at"] = now()
            write_status(status_path, status)
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "scripts/run_steering_sweep.py",
            "--model",
            args.model,
            "--layer",
            str(job["layer"]),
            "--direction-method",
            args.direction_method,
            "--seed",
            str(job["seed"]),
            "--num-direction-pairs",
            str(args.num_direction_pairs),
            "--num-eval-prompts",
            str(args.num_eval_prompts),
            "--eval-dataset",
            args.eval_dataset,
            f"--coefficients={args.coefficients}",
            "--coefficient-units",
            args.coefficient_units,
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--output-dir",
            str(output_dir),
            "--orthogonalize" if job["orthogonalize"] else "--no-orthogonalize",
        ]
        job_started = time.monotonic()
        status["current_job"] = {**job, "name": name, "started_at": now()}
        status["pending"] = jobs[index:]
        status["updated_at"] = now()
        write_status(status_path, status)

        with (output_dir / "run.log").open("a", encoding="utf-8") as log:
            log.write(f"[{now()}] {' '.join(command)}\n")
            log.flush()
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - job_started
        record = {**job, "name": name, "elapsed_seconds": elapsed, "finished_at": now()}
        if result.returncode != 0:
            record["returncode"] = result.returncode
            status["failed"].append(record)
            status["state"] = "failed"
            status["current_job"] = None
            status["updated_at"] = now()
            write_status(status_path, status)
            raise SystemExit(result.returncode)
        status["completed"].append(record)
        status["current_job"] = None
        status["pending"] = jobs[index + 1 :]
        status["updated_at"] = now()
        write_status(status_path, status)

    status["state"] = "complete"
    status["finished_at"] = now()
    status["updated_at"] = now()
    write_status(status_path, status)


if __name__ == "__main__":
    main()

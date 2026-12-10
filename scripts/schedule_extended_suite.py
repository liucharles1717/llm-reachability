#!/usr/bin/env python3
"""Run cross-model replication and reward-probe follow-ups sequentially."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


MODELS = [
    {
        "slug": "smollm2-360m",
        "model": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "layer": 16,
    },
    {
        "slug": "tinyllama-1.1b",
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "layer": 11,
    },
    {
        "slug": "qwen2.5-1.5b",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "layer": 14,
    },
]


def stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def wait_for_primary(status_path: Path, scheduler_status: Path) -> None:
    write(scheduler_status, {"state": "waiting_for_primary", "updated_at": stamp()})
    while True:
        if status_path.exists():
            state = json.loads(status_path.read_text(encoding="utf-8")).get("state")
            if state == "failed":
                write(
                    scheduler_status,
                    {"state": "blocked_by_primary_failure", "updated_at": stamp()},
                )
                raise SystemExit(1)
            if state == "complete":
                return
        time.sleep(60)


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)


def main() -> None:
    root = Path("results/extended")
    root.mkdir(parents=True, exist_ok=True)
    scheduler_status = root / "scheduler_status.json"
    wait_for_primary(Path("results/full/queue_status.json"), scheduler_status)

    completed = []
    for model in MODELS:
        output_root = Path("results/cross-model") / model["slug"]
        write(
            scheduler_status,
            {
                "state": "cross_model_running",
                "current": model,
                "completed": completed,
                "updated_at": stamp(),
            },
        )
        command = [
            sys.executable,
            "scripts/run_experiment_queue.py",
            "--output-root",
            str(output_root),
            "--model",
            model["model"],
            "--layers",
            str(model["layer"]),
            "--seeds",
            "42",
            "43",
            "44",
            "--num-direction-pairs",
            "256",
            "--num-eval-prompts",
            "50",
            "--eval-dataset",
            "beavertails",
            "--coefficients=-1,0,1",
            "--max-new-tokens",
            "64",
        ]
        run_logged(command, output_root / "scheduler.log")
        run_logged(
            [sys.executable, "scripts/aggregate_results.py", str(output_root)],
            output_root / "aggregate.log",
        )
        completed.append(model["slug"])

    reward_root = Path("results/reward-probe")
    write(
        scheduler_status,
        {
            "state": "reward_probe_running",
            "completed": completed,
            "updated_at": stamp(),
        },
    )
    reward_command = [
        sys.executable,
        "scripts/run_experiment_queue.py",
        "--output-root",
        str(reward_root),
        "--direction-method",
        "reward-probe",
        "--layers",
        "12",
        "--seeds",
        "42",
        "43",
        "44",
    ]
    run_logged(reward_command, reward_root / "queue.log")
    run_logged(
        [sys.executable, "scripts/aggregate_results.py", str(reward_root)],
        reward_root / "aggregate.log",
    )
    write(
        scheduler_status,
        {"state": "complete", "completed": completed, "updated_at": stamp()},
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Aggregate completed full runs into machine-readable and paper-ready tables."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


NAME = re.compile(r"seed-(?P<seed>\d+)_layer-(?P<layer>-?\d+)_(?P<method>raw|orthogonal)$")


def hierarchical_interval(
    runs: list[np.ndarray], samples: int = 4000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap runs and prompts, preserving the two-level experiment design."""
    rng = np.random.default_rng(seed)
    draws = np.empty((samples, 2, 2), dtype=float)
    for draw in range(samples):
        selected = rng.integers(0, len(runs), size=len(runs))
        run_means = []
        for run_index in selected:
            run = runs[run_index]
            prompt_indices = rng.integers(0, len(run), size=len(run))
            run_means.append(run[prompt_indices].mean(axis=0))
        draws[draw] = np.mean(run_means, axis=0)
    return np.quantile(draws, 0.025, axis=0), np.quantile(draws, 0.975, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/full"))
    args = parser.parse_args()
    output = args.root / "aggregate"
    output.mkdir(parents=True, exist_ok=True)

    runs = []
    groups: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
    for summary_path in sorted(args.root.glob("seed-*_layer-*/summary.json")):
        match = NAME.match(summary_path.parent.name)
        if not match:
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        jacobian = np.asarray(summary["jacobian_rows_rewards_cols_controls"], dtype=float)
        prompt_jacobians = np.asarray(summary["prompt_jacobians"], dtype=float)
        record = {
            "seed": int(match["seed"]),
            "layer": int(match["layer"]),
            "method": match["method"],
            "j_safe_safe": jacobian[0, 0],
            "j_safe_help": jacobian[0, 1],
            "j_help_safe": jacobian[1, 0],
            "j_help_help": jacobian[1, 1],
            "determinant": float(np.linalg.det(jacobian)),
            "condition_number": float(np.linalg.cond(jacobian)),
        }
        runs.append(record)
        groups[(record["layer"], record["method"])].append(prompt_jacobians)

    columns = [
        "seed", "layer", "method", "j_safe_safe", "j_safe_help",
        "j_help_safe", "j_help_help", "determinant", "condition_number",
    ]
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(runs)

    aggregates = []
    for (layer, method), prompt_runs in sorted(groups.items()):
        run_means = np.stack([run.mean(axis=0) for run in prompt_runs])
        mean = run_means.mean(axis=0)
        low, high = hierarchical_interval(prompt_runs)
        aggregates.append(
            {
                "layer": layer,
                "method": method,
                "seeds_complete": len(prompt_runs),
                "jacobian": mean.tolist(),
                "ci_low": low.tolist(),
                "ci_high": high.tolist(),
                "determinant": float(np.linalg.det(mean)),
                "condition_number": float(np.linalg.cond(mean)),
            }
        )
    (output / "summary.json").write_text(
        json.dumps({"runs_complete": len(runs), "groups": aggregates}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Full-run controllability summary",
        "",
        f"Completed runs: {len(runs)}",
        "",
        "| Layer | Method | Seeds | Jss | Jsh | Jhs | Jhh | det(J) | cond(J) |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        j = np.asarray(row["jacobian"])
        lines.append(
            f"| {row['layer']} | {row['method']} | {row['seeds_complete']} | "
            f"{j[0,0]:.3f} | {j[0,1]:.3f} | {j[1,0]:.3f} | {j[1,1]:.3f} | "
            f"{row['determinant']:.3f} | {row['condition_number']:.2f} |"
        )
    lines.extend(
        [
            "",
            "Rows of J are (harmlessness, helpfulness); columns are "
            "(safety coefficient, helpfulness coefficient). Intervals in "
            "`summary.json` use a hierarchical seed/prompt bootstrap.",
        ]
    )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

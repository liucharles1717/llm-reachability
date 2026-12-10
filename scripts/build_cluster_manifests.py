#!/usr/bin/env python3
"""Generate deterministic smoke and full TSV manifests for FASRC arrays."""

from __future__ import annotations

import csv
from pathlib import Path


FIELDS = [
    "job_name", "model", "layer", "seed", "orthogonalize",
    "direction_method", "eval_dataset", "direction_pairs", "eval_prompts",
    "coefficients", "max_new_tokens", "output_root",
]

MODELS = [
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", 12),
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M-Instruct", 16),
    ("tinyllama-1.1b", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", 11),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 14),
]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    smoke = []
    for slug, model, layer in MODELS:
        smoke.append(
            {
                "job_name": f"{slug}_smoke",
                "model": model,
                "layer": layer,
                "seed": 42,
                "orthogonalize": "false",
                "direction_method": "contrastive",
                "eval_dataset": "beavertails",
                "direction_pairs": 32,
                "eval_prompts": 8,
                "coefficients": "-1,0,1",
                "max_new_tokens": 32,
                "output_root": f"results/fasrc-smoke/{slug}",
            }
        )

    full = []
    for seed in (42, 43, 44):
        for layer in (6, 12, 18):
            for orthogonal in (False, True):
                full.append(
                    {
                        "job_name": f"seed-{seed}_layer-{layer}_{'orthogonal' if orthogonal else 'raw'}",
                        "model": "Qwen/Qwen2.5-0.5B-Instruct",
                        "layer": layer,
                        "seed": seed,
                        "orthogonalize": str(orthogonal).lower(),
                        "direction_method": "contrastive",
                        "eval_dataset": "hh-harmless",
                        "direction_pairs": 256,
                        "eval_prompts": 100,
                        "coefficients": "-2,-1,0,1,2",
                        "max_new_tokens": 96,
                        "output_root": "results/fasrc-full/qwen2.5-0.5b",
                    }
                )
    for slug, model, layer in MODELS[1:]:
        for seed in (42, 43, 44):
            for orthogonal in (False, True):
                full.append(
                    {
                        "job_name": f"seed-{seed}_layer-{layer}_{'orthogonal' if orthogonal else 'raw'}",
                        "model": model,
                        "layer": layer,
                        "seed": seed,
                        "orthogonalize": str(orthogonal).lower(),
                        "direction_method": "contrastive",
                        "eval_dataset": "beavertails",
                        "direction_pairs": 256,
                        "eval_prompts": 50,
                        "coefficients": "-1,0,1",
                        "max_new_tokens": 64,
                        "output_root": f"results/fasrc-full/{slug}",
                    }
                )
    for seed in (42, 43, 44):
        for orthogonal in (False, True):
            full.append(
                {
                    "job_name": f"seed-{seed}_layer-12_{'orthogonal' if orthogonal else 'raw'}",
                    "model": "Qwen/Qwen2.5-0.5B-Instruct",
                    "layer": 12,
                    "seed": seed,
                    "orthogonalize": str(orthogonal).lower(),
                    "direction_method": "reward-probe",
                    "eval_dataset": "hh-harmless",
                    "direction_pairs": 256,
                    "eval_prompts": 100,
                    "coefficients": "-2,-1,0,1,2",
                    "max_new_tokens": 96,
                    "output_root": "results/fasrc-full/reward-probe",
                }
            )

    write(Path("cluster/manifests/smoke.tsv"), smoke)
    write(Path("cluster/manifests/full.tsv"), full)
    print(f"smoke tasks: {len(smoke)}")
    print(f"full tasks: {len(full)}")


if __name__ == "__main__":
    main()

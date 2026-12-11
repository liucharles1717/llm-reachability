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


# Optional 13th column read by cluster/fasrc_gpu_array.sbatch (default absolute).
RELATIVE_FIELDS = [*FIELDS, "coefficient_units"]

# Relative grid chosen from measured activation norms
# (scripts/measure_activation_norms.py): absolute +-1 corresponded to 0.0047
# (SmolLM2 L16), 0.021 (Qwen2.5-1.5B L14), 0.066 (Qwen2.5-0.5B L12) and 0.22
# (TinyLlama L11) of the mean final-token norm. Steering was behaviourally
# active at 0.066-0.22 and inert at <=0.021, so this grid brackets the active
# range with the same relative dose for every model.
RELATIVE_COEFFICIENTS = "-0.2,-0.1,0,0.1,0.2"


def write(path: Path, rows: list[dict], fields: list[str] = FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", lineterminator="\n"
        )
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

    relative = []
    for slug, model, layer in MODELS:
        for seed in (42, 43, 44):
            for orthogonal in (False, True):
                relative.append(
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
                        "coefficients": RELATIVE_COEFFICIENTS,
                        "max_new_tokens": 64,
                        "output_root": f"results/fasrc-relative/{slug}",
                        "coefficient_units": "relative",
                    }
                )

    write(Path("cluster/manifests/smoke.tsv"), smoke)
    write(Path("cluster/manifests/full.tsv"), full)
    write(Path("cluster/manifests/relative.tsv"), relative, RELATIVE_FIELDS)
    print(f"smoke tasks: {len(smoke)}")
    print(f"full tasks: {len(full)}")
    print(f"relative tasks: {len(relative)}")


if __name__ == "__main__":
    main()

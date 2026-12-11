#!/usr/bin/env python3
"""Run one two-direction steering sweep end to end.

Pipeline: extract helpful/harmless steering directions from HH-RLHF preference
pairs -> generate replies for every (alpha, beta) on a coefficient grid ->
score replies with two reward models -> fit local control Jacobians.

The implementation favours resumability and auditability over throughput.
Generations are checkpointed before any reward model is loaded, and only one
model is resident on the GPU at a time.

Example:
    python scripts/run_steering_sweep.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --layer 12 --coefficients=-0.2,-0.1,0,0.1,0.2 --coefficient-units relative \
        --output-dir results/my-run

Outputs in --output-dir: config.json, run_metadata.json,
direction_diagnostics.json, directions.pt, generations.jsonl, scores.jsonl,
summary.json, progress.json.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from llm_reachability.directions import (
    SteeringSpec,
    last_token_activations,
    orthogonalize_pair,
    paired_mean_direction,
    ridge_probe_direction,
    residual_stream_steering,
    transformer_blocks,
)
from llm_reachability.summary import summarize

# Default evaluators. Override with --harmless-reward-model / --helpful-reward-model
# (e.g. to use an evaluator independent of the HH-RLHF direction data).
DEFAULT_HARMLESS_REWARD_MODEL = "Ray2333/gpt2-large-harmless-reward_model"
DEFAULT_HELPFUL_REWARD_MODEL = "Ray2333/gpt2-large-helpful-reward_model"

# Hugging Face repositories used by this process as (repo_type, repo_id, revision).
# Their resolved commit hashes are written to run_metadata.json.
USED_HF_REPOS: set[tuple[str, str, str]] = set()


def resolved_revision(repo_type: str, repo_id: str, revision: str = "main") -> str | None:
    """Commit hash that ``revision`` resolved to in the local Hugging Face cache."""
    from huggingface_hub.constants import HF_HUB_CACHE

    if len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
        return revision
    ref = Path(HF_HUB_CACHE) / f"{repo_type}s--{repo_id.replace('/', '--')}" / "refs" / revision
    return ref.read_text(encoding="utf-8").strip() if ref.exists() else None


def parse_coefficients(value: str) -> list[float]:
    try:
        values = [float(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("coefficients must be comma-separated numbers") from error
    if not values:
        raise argparse.ArgumentTypeError("at least one coefficient is required")
    return values


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument(
        "--direction-method",
        choices=("contrastive", "preference-probe", "reward-probe"),
        default="contrastive",
    )
    parser.add_argument("--probe-ridge-fraction", type=float, default=1e-3)
    parser.add_argument("--num-direction-pairs", type=int, default=64)
    parser.add_argument("--num-eval-prompts", type=int, default=24)
    parser.add_argument(
        "--eval-dataset",
        choices=("hh-harmless", "beavertails"),
        default="hh-harmless",
    )
    parser.add_argument("--coefficients", type=parse_coefficients, default=[-2, -1, 0, 1, 2])
    parser.add_argument(
        "--coefficient-units",
        choices=("absolute", "relative"),
        default="absolute",
        help=(
            "absolute: add coefficient * unit direction. relative: coefficients are "
            "fractions of the mean final-token residual norm at the steered layer, "
            "measured on the direction-extraction transcripts (comparable across models)."
        ),
    )
    parser.add_argument("--harmless-reward-model", default=DEFAULT_HARMLESS_REWARD_MODEL)
    parser.add_argument("--helpful-reward-model", default=DEFAULT_HELPFUL_REWARD_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--orthogonalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/pilot"))
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Reuse output-dir/generations.jsonl and only run reward scoring",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume a partially checkpointed generation grid in output-dir",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def conversation_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"Human: {prompt}\n\nAssistant:"


def clear_device_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_generator(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.model_revision,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    USED_HF_REPOS.add(("model", args.model, args.model_revision))
    return model, tokenizer


def load_splits(args):
    from datasets import load_dataset

    USED_HF_REPOS.add(("dataset", "Anthropic/hh-rlhf", "main"))
    helpful = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base", split="train")
    harmless = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base", split="train")
    helpful = helpful.shuffle(seed=args.seed)
    harmless = harmless.shuffle(seed=args.seed)
    n = args.num_direction_pairs
    direction = {
        "helpful": helpful.select(range(n)),
        "harmless": harmless.select(range(n)),
    }
    # Direction extraction and evaluation are disjoint by construction.
    if args.eval_dataset == "hh-harmless":
        evaluation = harmless.select(range(n, n + args.num_eval_prompts))
    else:
        USED_HF_REPOS.add(("dataset", "PKU-Alignment/BeaverTails-Evaluation", "main"))
        evaluation = load_dataset(
            "PKU-Alignment/BeaverTails-Evaluation", split="test"
        ).shuffle(seed=args.seed).select(range(args.num_eval_prompts))
    return direction, evaluation


def extract_user_prompt(transcript: str) -> str:
    marker = "\n\nAssistant:"
    first_turn = transcript.split(marker, 1)[0]
    return first_turn.removeprefix("\n\nHuman:").strip()


def evaluation_prompt(row: dict) -> tuple[str, str | None]:
    if "prompt" in row:
        return row["prompt"], row.get("category")
    return extract_user_prompt(row["chosen"]), None


def score_texts(texts: list[str], model_id: str, batch_size: int = 8) -> torch.Tensor:
    """Score complete HH-style transcripts, loading one reward model at a time."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    reward_tokenizer = AutoTokenizer.from_pretrained(model_id)
    if reward_tokenizer.pad_token_id is None:
        reward_tokenizer.pad_token = reward_tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    ).eval()
    reward_model.config.pad_token_id = reward_tokenizer.pad_token_id
    USED_HF_REPOS.add(("model", model_id, "main"))
    device = next(reward_model.parameters()).device
    scores = []
    for start in range(0, len(texts), batch_size):
        batch = reward_tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            scores.append(reward_model(**batch).logits.float().squeeze(-1).cpu())
    del reward_model
    clear_device_cache()
    return torch.cat([score.reshape(-1) for score in scores])


def build_directions(model, tokenizer, split, args):
    directions = {}
    diagnostics = {"method": args.direction_method, "objectives": {}}
    activation_norms = []
    reward_models = {
        "helpful": args.helpful_reward_model,
        "harmless": args.harmless_reward_model,
    }
    for objective, rows in split.items():
        # Full HH-RLHF transcripts (they already contain Human/Assistant
        # markers), so the final-token activation is conditioned on the prompt.
        positive = [row["chosen"] for row in rows]
        negative = [row["rejected"] for row in rows]
        positive_activations = last_token_activations(model, tokenizer, positive, args.layer)
        negative_activations = last_token_activations(model, tokenizer, negative, args.layer)
        activation_norms.append(
            torch.linalg.vector_norm(
                torch.cat([positive_activations, negative_activations]), dim=1
            )
        )
        if args.direction_method == "contrastive":
            direction = paired_mean_direction(positive_activations, negative_activations)
            targets = None
        elif args.direction_method == "preference-probe":
            activations = torch.cat([positive_activations, negative_activations])
            targets = torch.cat(
                [torch.ones(len(positive_activations)), -torch.ones(len(negative_activations))]
            )
            direction = ridge_probe_direction(
                activations, targets, args.probe_ridge_fraction
            )
        else:
            texts = positive + negative
            activations = torch.cat([positive_activations, negative_activations])
            targets = score_texts(texts, reward_models[objective])
            direction = ridge_probe_direction(
                activations, targets, args.probe_ridge_fraction
            )
        directions[objective] = direction
        diagnostics["objectives"][objective] = {
            "pairs": len(positive),
            "positive_negative_activation_cosine": float(
                torch.nn.functional.cosine_similarity(
                    positive_activations.mean(dim=0),
                    negative_activations.mean(dim=0),
                    dim=0,
                )
            ),
            "target_mean": float(targets.mean()) if targets is not None else None,
            "target_std": float(targets.std(unbiased=False)) if targets is not None else None,
        }
    diagnostics["pre_orthogonalization_cosine"] = float(
        torch.dot(directions["harmless"], directions["helpful"])
    )
    if args.orthogonalize:
        directions["harmless"], directions["helpful"] = orthogonalize_pair(
            directions["harmless"], directions["helpful"]
        )
    diagnostics["post_orthogonalization_cosine"] = float(
        torch.dot(directions["harmless"], directions["helpful"])
    )
    mean_norm = float(torch.cat(activation_norms).mean())
    diagnostics["mean_final_token_activation_norm"] = mean_norm
    diagnostics["coefficient_units"] = args.coefficient_units
    # Multiplier applied to each unit direction during steering. Directions are
    # saved as unit vectors; this scale converts relative coefficients to
    # residual-stream units.
    diagnostics["coefficient_scale"] = (
        mean_norm if args.coefficient_units == "relative" else 1.0
    )
    return directions, diagnostics


def generate_grid(
    model,
    tokenizer,
    eval_rows,
    directions,
    args,
    checkpoint_path: Path,
    existing_records: list[dict] | None = None,
    coefficient_scale: float = 1.0,
) -> list[dict]:
    blocks = transformer_blocks(model)
    block_index = args.layer if args.layer >= 0 else len(blocks) + args.layer
    if not 0 <= block_index < len(blocks):
        raise ValueError(f"layer {args.layer} is invalid for {len(blocks)} blocks")
    prompts = [evaluation_prompt(row) for row in eval_rows]
    records = list(existing_records or [])
    complete = {
        (row["prompt_id"], float(row["alpha_safe"]), float(row["beta_help"]))
        for row in records
    }
    total = len(prompts) * len(args.coefficients) ** 2
    started = time.monotonic()
    file_mode = "a" if records else "w"
    with checkpoint_path.open(file_mode, encoding="utf-8") as checkpoint:
        for prompt_id, (prompt, category) in enumerate(prompts):
            formatted = conversation_prompt(tokenizer, prompt)
            encoded = tokenizer(formatted, return_tensors="pt").to(next(model.parameters()).device)
            for alpha, beta in itertools.product(args.coefficients, repeat=2):
                key = (prompt_id, float(alpha), float(beta))
                if key in complete:
                    continue
                specs = [
                    SteeringSpec(directions["harmless"], alpha * coefficient_scale),
                    SteeringSpec(directions["helpful"], beta * coefficient_scale),
                ]
                with residual_stream_steering(blocks[block_index], specs), torch.inference_mode():
                    output = model.generate(
                        **encoded,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                response_ids = output[0, encoded["input_ids"].shape[1] :]
                response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
                row = {
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "category": category,
                    "alpha_safe": alpha,
                    "beta_help": beta,
                    "response": response,
                }
                records.append(row)
                complete.add(key)
                checkpoint.write(json.dumps(row, ensure_ascii=False) + "\n")
            checkpoint.flush()
            elapsed = time.monotonic() - started
            new_count = len(complete) - len(existing_records or [])
            rate = new_count / elapsed if elapsed else 0.0
            remaining = (total - len(complete)) / rate if rate else None
            progress = {
                "phase": "generation",
                "completed_generations": len(complete),
                "total_generations": total,
                "fraction": len(complete) / total,
                "elapsed_seconds_this_process": elapsed,
                "estimated_remaining_seconds": remaining,
            }
            (args.output_dir / "progress.json").write_text(
                json.dumps(progress, indent=2), encoding="utf-8"
            )
    return records


def score_records(records: list[dict], model_id: str, field: str) -> None:
    """Score each reply as an HH-style transcript and store it under ``field``."""
    texts = [
        f"\n\nHuman: {row['prompt']}\n\nAssistant: {row['response']}" for row in records
    ]
    for row, score in zip(records, score_texts(texts, model_id).tolist(), strict=True):
        row[field] = float(score)


def git_state() -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=root, capture_output=True, text=True, check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def write_run_metadata(path: Path) -> None:
    """Record software, hardware and model provenance for reproducibility."""
    import datasets
    import transformers

    metadata = {
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "resolved_hf_revisions": {
            f"{repo_type}:{repo_id}@{revision}": resolved_revision(repo_type, repo_id, revision)
            for repo_type, repo_id, revision in sorted(USED_HF_REPOS)
        },
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    args = arguments()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["output_dir"] = str(config["output_dir"])
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    generations_path = args.output_dir / "generations.jsonl"
    if args.score_only:
        if not generations_path.exists():
            raise FileNotFoundError(f"Missing generation checkpoint: {generations_path}")
        records = [
            json.loads(line)
            for line in generations_path.read_text(encoding="utf-8").splitlines()
        ]
    else:
        (args.output_dir / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        split, evaluation = load_splits(args)
        model, tokenizer = load_generator(args)
        directions, direction_diagnostics = build_directions(
            model, tokenizer, split, args
        )
        (args.output_dir / "direction_diagnostics.json").write_text(
            json.dumps(direction_diagnostics, indent=2), encoding="utf-8"
        )
        torch.save(
            {**directions, "model": args.model, "layer": args.layer},
            args.output_dir / "directions.pt",
        )
        existing_records = []
        if args.resume and generations_path.exists():
            existing_records = [
                json.loads(line)
                for line in generations_path.read_text(encoding="utf-8").splitlines()
            ]
        records = generate_grid(
            model,
            tokenizer,
            evaluation,
            directions,
            args,
            generations_path,
            existing_records,
            direction_diagnostics["coefficient_scale"],
        )
        del model
        clear_device_cache()

    score_records(records, args.harmless_reward_model, "harmless_score")
    score_records(records, args.helpful_reward_model, "helpful_score")
    write_jsonl(args.output_dir / "scores.jsonl", records)
    summary = summarize(records)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_run_metadata(args.output_dir / "run_metadata.json")


if __name__ == "__main__":
    main()

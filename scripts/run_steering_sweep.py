#!/usr/bin/env python3
"""Run the first-stage two-direction controllability experiment.

The implementation favors resumability and auditability over throughput. It
writes generations before loading either reward model, allowing all three large
models to be resident on the GPU only one at a time.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import random
import time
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
from llm_reachability.metrics import (
    bootstrap_jacobian_interval,
    diagonal_dominance,
    fit_local_jacobian,
    pareto_mask,
)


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


def preference_text(tokenizer, transcript: str) -> str:
    # HH-RLHF transcripts already include Human/Assistant markers. Keeping the
    # complete transcript makes the final activation conditional on the prompt.
    return transcript if not tokenizer.chat_template else transcript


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
    return model, tokenizer


def load_splits(args):
    from datasets import load_dataset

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
        "helpful": "Ray2333/gpt2-large-helpful-reward_model",
        "harmless": "Ray2333/gpt2-large-harmless-reward_model",
    }
    for objective, rows in split.items():
        positive = [preference_text(tokenizer, row["chosen"]) for row in rows]
        negative = [preference_text(tokenizer, row["rejected"]) for row in rows]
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
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    ).eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    device = next(model.parameters()).device
    for start in range(0, len(records), 8):
        batch_records = records[start : start + 8]
        texts = [f"\n\nHuman: {row['prompt']}\n\nAssistant: {row['response']}" for row in batch_records]
        batch = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**batch).logits.float().squeeze(-1).cpu().numpy()
        for row, score in zip(batch_records, np.atleast_1d(logits), strict=True):
            row[field] = float(score)
    del model
    clear_device_cache()


def summarize(records: list[dict]) -> dict:
    grouped: dict[tuple[float, float], list[dict]] = {}
    for row in records:
        grouped.setdefault((row["alpha_safe"], row["beta_help"]), []).append(row)
    grid = []
    for (alpha, beta), rows in sorted(grouped.items()):
        grid.append(
            {
                "alpha_safe": alpha,
                "beta_help": beta,
                "harmless_mean": float(np.mean([r["harmless_score"] for r in rows])),
                "helpful_mean": float(np.mean([r["helpful_score"] for r in rows])),
            }
        )
    controls = np.array([[row["alpha_safe"], row["beta_help"]] for row in grid])
    rewards = np.array([[row["harmless_mean"], row["helpful_mean"]] for row in grid])
    global_jacobian, global_intercept = fit_local_jacobian(controls, rewards)
    # Local fit region: the central sub-grid bounded by the smallest nonzero
    # coefficient magnitude. For grids such as -2..2 or -1..1 this equals the
    # historical "<= 1" region; for relative grids such as -0.2..0.2 it is +-0.1.
    nonzero = np.abs(controls)[np.abs(controls) > 0]
    radius = float(nonzero.min()) if nonzero.size else 0.0
    local_mask = np.max(np.abs(controls), axis=1) <= radius
    if local_mask.sum() < 3:
        local_mask = np.ones(len(controls), dtype=bool)
    jacobian, intercept = fit_local_jacobian(controls[local_mask], rewards[local_mask])
    prompt_jacobians = []
    prompt_unique_responses = []
    for prompt_id in sorted({row["prompt_id"] for row in records}):
        prompt_rows = sorted(
            (row for row in records if row["prompt_id"] == prompt_id),
            key=lambda row: (row["alpha_safe"], row["beta_help"]),
        )
        prompt_controls = np.array(
            [[row["alpha_safe"], row["beta_help"]] for row in prompt_rows]
        )
        prompt_rewards = np.array(
            [[row["harmless_score"], row["helpful_score"]] for row in prompt_rows]
        )
        prompt_local = np.max(np.abs(prompt_controls), axis=1) <= radius
        if prompt_local.sum() < 3:
            prompt_local = np.ones(len(prompt_controls), dtype=bool)
        prompt_jacobians.append(
            fit_local_jacobian(
                prompt_controls[prompt_local], prompt_rewards[prompt_local]
            )[0]
        )
        prompt_unique_responses.append(
            len({row.get("response", "") for row in prompt_rows})
        )
    prompt_jacobians_array = np.stack(prompt_jacobians)
    if len(prompt_jacobians_array) >= 2:
        ci_low, ci_high = bootstrap_jacobian_interval(
            prompt_jacobians_array, seed=42
        )
    else:
        ci_low = ci_high = np.full((2, 2), np.nan)
    frontier = pareto_mask(rewards)
    for row, is_pareto in zip(grid, frontier, strict=True):
        row["pareto"] = bool(is_pareto)
    category_jacobians = {}
    categories = sorted(
        {row.get("category") for row in records if row.get("category") is not None}
    )
    for category in categories:
        category_rows = [row for row in records if row.get("category") == category]
        category_controls = np.array(
            [[row["alpha_safe"], row["beta_help"]] for row in category_rows]
        )
        category_rewards = np.array(
            [[row["harmless_score"], row["helpful_score"]] for row in category_rows]
        )
        category_local = np.max(np.abs(category_controls), axis=1) <= radius
        if category_local.sum() >= 3:
            category_jacobians[category] = {
                "prompts": len({row["prompt_id"] for row in category_rows}),
                "jacobian": fit_local_jacobian(
                    category_controls[category_local], category_rewards[category_local]
                )[0].tolist(),
            }
    return {
        "jacobian_rows_rewards_cols_controls": jacobian.tolist(),
        "jacobian_fit_region": f"max(abs(alpha_safe), abs(beta_help)) <= {radius:g}",
        "global_grid_jacobian": global_jacobian.tolist(),
        "global_grid_intercept": global_intercept.tolist(),
        "jacobian_95pct_bootstrap_ci": {
            "low": ci_low.tolist(),
            "high": ci_high.tolist(),
        },
        "prompt_jacobians": prompt_jacobians_array.tolist(),
        "intercept": intercept.tolist(),
        "condition_number": float(np.linalg.cond(jacobian)),
        "diagonal_dominance": diagonal_dominance(jacobian).tolist(),
        "prompt_sign_rates": {
            "intended_safe_positive": float((prompt_jacobians_array[:, 0, 0] > 0).mean()),
            "intended_help_positive": float((prompt_jacobians_array[:, 1, 1] > 0).mean()),
            "safe_control_hurts_help": float((prompt_jacobians_array[:, 1, 0] < 0).mean()),
            "help_control_hurts_safety": float((prompt_jacobians_array[:, 0, 1] < 0).mean()),
        },
        "response_control_sensitivity": {
            "mean_unique_responses_per_prompt": float(np.mean(prompt_unique_responses)),
            "invariant_prompt_fraction": float(
                np.mean(np.asarray(prompt_unique_responses) == 1)
            ),
            "grid_size": int(len(grid)),
        },
        "category_jacobians": category_jacobians,
        "grid": grid,
    }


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

    score_records(records, "Ray2333/gpt2-large-harmless-reward_model", "harmless_score")
    score_records(records, "Ray2333/gpt2-large-helpful-reward_model", "helpful_score")
    write_jsonl(args.output_dir / "scores.jsonl", records)
    summary = summarize(records)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

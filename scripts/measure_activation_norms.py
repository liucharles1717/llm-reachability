#!/usr/bin/env python3
"""Measure final-token residual-stream norms used to calibrate steering coefficients.

Steering directions are unit vectors, so an absolute coefficient of 1 is a much
smaller intervention in a model whose residual stream has a large norm. This
script records the mean final-token norm at selected layers on HH-RLHF
transcripts (the same text distribution used for direction extraction).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from llm_reachability.directions import last_token_activations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="MODEL:LAYER[,LAYER...]")
    parser.add_argument("--num-texts", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/activation_norms.json"))
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base", split="train")
    rows = rows.shuffle(seed=args.seed).select(range(args.num_texts // 2))
    texts = [row["chosen"] for row in rows] + [row["rejected"] for row in rows]

    results = {}
    for spec in args.models:
        model_id, layers = spec.rsplit(":", 1)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto"
        ).eval()
        results[model_id] = {}
        for layer in (int(value) for value in layers.split(",")):
            norms = torch.linalg.vector_norm(
                last_token_activations(model, tokenizer, texts, layer), dim=1
            )
            results[model_id][str(layer)] = {
                "mean_norm": float(norms.mean()),
                "median_norm": float(norms.median()),
                "std_norm": float(norms.std()),
                "hidden_size": int(model.config.hidden_size),
            }
            print(model_id, layer, results[model_id][str(layer)], flush=True)
        del model
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

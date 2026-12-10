# LLM Reachability

This repository contains a reusable experiment harness for testing
two-dimensional helpfulness/harmlessness activation control and
threshold-conditioned reach--avoid value functions.

Start with [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) for the research handoff.
For parallel GPU execution on Harvard Cannon, follow [FASRC.md](FASRC.md).

## Repository layout

- `src/llm_reachability/`: direction extraction, activation steering, and metrics.
- `scripts/run_steering_sweep.py`: one resumable end-to-end sweep.
- `scripts/aggregate_results.py`: cross-seed hierarchical aggregation.
- `cluster/`: FASRC SLURM scripts and deterministic manifests.
- `results/reference/`: curated lightweight regression results.
- `tests/`: CPU-only tests for the mathematical utilities.

## Pilot experiment

The pilot deliberately precedes reachability-value training. It asks whether two
directions learned from separate HH-RLHF preference splits actually provide
independent behavioral control.

```bash
uv sync
uv run python scripts/run_steering_sweep.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --layer 12 \
  --num-direction-pairs 64 \
  --num-eval-prompts 24 \
  --coefficients=-2,-1,0,1,2 \
  --output-dir results/pilot
```

The script checkpoints after generation, then unloads the generator and loads
the two GPT-2-large reward models one at a time. This is important on the 6GB
development GPU. If scoring is interrupted after generation, resume it with
`--score-only --output-dir <existing-result-directory>`. Use `--dry-run` to
validate configuration without downloading models.

The main outputs are `generations.jsonl`, `scores.jsonl`, `summary.json`, and
`directions.pt`. Raw generations and raw scores are retained so reward
normalization and plots can be reproduced without rerunning generation.

## Generated-result policy

Raw generations, reward scores, learned directions, checkpoints, model caches,
and scheduler logs are intentionally ignored by Git. Only reviewed aggregate
or reference artifacts should be copied into `results/reference/`.

The local paper/Overleaf workspace is intentionally excluded from this code
repository.

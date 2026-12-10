# Result artifacts

Experiment commands write raw artifacts below `results/`. These artifacts are
ignored by Git because they can be large, contain benchmark prompts, and change
while jobs are running.

Each run normally contains:

- `config.json`
- `direction_diagnostics.json`
- `directions.pt`
- `generations.jsonl`
- `scores.jsonl`
- `summary.json`

Recompute a run summary without generation:

```bash
python scripts/summarize_results.py results/path/to/run
```

Aggregate a directory of seed/layer runs:

```bash
python scripts/aggregate_results.py results/path/to/model-root
```

Only reviewed, lightweight artifacts belong in `results/reference/`. The first
full Qwen result is included there as a regression reference; it is not a final
multi-seed claim.

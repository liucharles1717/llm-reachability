# Result artifacts

Experiment commands write raw artifacts under `results/`. Everything here is
**git-ignored** except this file and `results/reference/`, because raw outputs
are large, contain benchmark prompts and change while jobs are running.

| Directory (on cluster storage) | Contents |
|---|---|
| `fasrc-smoke/` | 4-model smoke runs |
| `fasrc-full/<model>/` | absolute-coefficient runs (`cluster/manifests/full.tsv`) |
| `fasrc-relative/<model>/` | norm-relative runs (`cluster/manifests/relative.tsv`) |
| `<root>/aggregate/` | output of `scripts/aggregate_results.py` |
| `reference/` | curated, tracked summaries (see its README) |

See README §4 for the files inside each run directory. To recompute a run
summary without a GPU:

```bash
python scripts/summarize_results.py results/path/to/run
```

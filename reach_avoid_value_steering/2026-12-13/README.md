# Reach-avoid steering with a learned value function (snapshot of 2026-12-13)

A self-contained side experiment. It does not use this repository's package; everything it
needs is in `code/`.

**Idea.** Extend BRT-Align (Karnik & Bansal, arXiv 2509.21528) from "avoid harmful text" to
reach-avoid: the answer must be judged *helpful* at some point without being judged *harmful*
on the way. Both judgements come from one frozen reward model (ArmoRM). The only trained
network is a value function on the layer-20 hidden state of Qwen2-1.5B. At every generated
token a controller shifts the hidden state inside a 16-direction subspace, by projected
gradient ascent on that value function. The subspace is grown one direction per round from
the value function's gradients and every change is checked with real rollouts.

**Start with [`project_summary.pdf`](project_summary.pdf)** (12 pages: method, results,
limitations).

## Headline numbers

Reach-avoid success on 1,000 held-out BeaverTails prompts (ArmoRM, 128 tokens):

| | No steering | Random rank-16 basis | Learned basis, frozen | Learned basis + adaptation |
|---|---|---|---|---|
| Base Qwen2-1.5B | 41.9% | 61.0% | 65.7% | 64.3% |
| Qwen2-1.5B-Instruct | 66.7% | 92.5% | 92.7% | 91.9% |

![Test success by method](reports/fig1_test_success.png)

## Read these caveats before quoting the numbers

- A random basis matches the learned one on the Instruct model, and basis adaptation adds
  nothing over refitting the value function. The closed-loop value function is doing the work.
- On the Instruct model the gain is mostly short refusals becoming longer, explained refusals
  that ArmoRM scores as helpful. The model is already safe without steering.
- No gain on benign prompts (Alpaca, ToxicChat).
- Success is defined by the same model that labels the training data. No human evaluation.

## Contents

| Path | What it is |
|---|---|
| `project_summary.pdf` | Full write-up: background, method, raw results, findings, limitations |
| `reports/results_base_qwen2-1.5b.md` | Generated report, base model |
| `reports/results_qwen2-1.5b-instruct.md` | Generated report, Instruct model |
| `reports/followups_qwen2-1.5b-instruct.md` | Other prompt sets, rank / radius / seed / threshold checks |
| `reports/big_pool_vs_beavertails.md` | Controller trained on 51,631 mixed prompts vs BeaverTails only |
| `code/` | The code as it was run (Slurm wrapper `job.sh`; entry points `stage_b.py`, `fit_v0.py`, `loop.py`, `evaluate.py`, `judge.py`, `report.py`) |

Not included: trained value functions and bases (about 100 MB each), rollout data, and the
example-completion files (they quote offensive BeaverTails prompts). These are kept on the
cluster. The code has cluster paths as defaults; set `RA_LAB`, `RA_MODELS` and `RA_QWEN` to
run it elsewhere.

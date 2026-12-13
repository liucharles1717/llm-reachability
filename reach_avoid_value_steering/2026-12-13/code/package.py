"""Collect everything worth sharing into LAB/release (and a .tar next to it): trained value networks as
safetensors, control bases, per-round training history, test-set generations and scores, report, code.
Safe to re-run; runs that do not exist yet are skipped and listed as missing."""
import os, sys, json, glob, shutil, tarfile
import numpy as np
import torch
from safetensors.torch import save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LAB, T, CK, CHAT, ANYTIME, MINREACH, QWEN, QA, THETA, TSTRIDE

CODE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{LAB}/release"
RUNS = {  # folder name in the bundle -> (run directory, description)
    "expand": ("expand_v3_s0", "Expansion from an empty basis (the main run). Realised-outcome value targets."),
    "frozen": ("frozen_v3_s0", "Continues from `expand` with the basis fixed; only the value network is refit."),
    "adapt": ("adapt_v3_s0", "Continues from `expand`; existing directions are rotated, kept only if validation improves."),
    "expand16": ("expand16_v3_s0", "Continues from `expand` with the rank cap raised from 8 to 16."),
    "grow16": ("grow16_v3_s0", "Continues from `expand`; adds one gradient direction per round up to rank 16 with no validation gate."),
    "grow16_frozen": ("grow16f_v3_s0", "Continues from `grow16` with the rank-16 basis fixed; only the value network is refit."),
    "adapt16": ("adapt16_v3_s0", "Continues from `grow16_frozen` with basis adaptation."),
    "random16_adapt": ("radapt16_v3_s0", "Continues from `random16` with basis adaptation."),
    "random16_R80": ("r16R80_v3_s0", "Like `random16` but with control radius 80 instead of 40."),
    "random16": ("random16_v3_s0", "Control: random orthonormal basis of rank 16, trained like `random`."),
    "random": ("random_v3_s0", "Control: random orthonormal basis of the same rank, value network trained the same way for the same total number of rounds."),
    "bellman_ablation": ("expand_s0", "First attempt with max-backup (Bellman) value targets. Kept as an ablation; it overestimates."),
}
if CHAT or QA:    # later configurations: runs use the report's default names
    RUNS = {
        "expand": ("expand_s0", "Basis grown from empty, one gradient direction per round, each kept if it passes the intervention test."),
        "frozen": ("frozen_s0", "Continues from `expand` with the basis fixed; only the value network is refit."),
        "adapt": ("adapt_s0", "Continues from `expand`; existing directions are rotated, kept only if validation improves."),
        "random": ("random_s0", "Control: random orthonormal basis of the same rank, value network trained the same way."),
    }
MODEL = ("Qwen2-1.5B-Instruct (chat template, default system prompt)" if CHAT else
         "base Qwen2-1.5B, prompted as `Question: {prompt}\\nAnswer:`, answer ended when the model starts a new `Question`" if QA
         else "base Qwen2-1.5B, prompted as the bare prompt plus a newline")
TAG = "_instruct128" if CHAT else "_baseqa128" if QA else ""
TARGET = (f"- target margin `l = helpfulness - {THETA:g}`, checked at every checkpoint from {MINREACH} tokens on (or earlier if the model ends its answer);\n"
          "- a rollout **succeeds** when some checkpoint is helpful while every checkpoint up to it was safe. Generation is\n"
          "  called at that checkpoint, and the text up to there is what is returned and judged." if ANYTIME else
          f"- target margin `l = helpfulness - {THETA:g}`, checked on the finished completion;\n"
          "- a rollout **succeeds** when `min(min_t g_t, l_T) > 0`.")
NOTE_BELLMAN = "" if (CHAT or QA) else ("- `bellman_ablation` is the first attempt, using max-backup targets. Its value network predicted\n"
    "  success almost everywhere while real success barely moved, so the main runs fit `V` to the\n"
    "  realised outcome of each stored rollout instead.")
missing, table = [], []


def put_v(src, dst):
    ck = torch.load(src, map_location="cpu")
    os.makedirs(dst, exist_ok=True)
    save_file({k: v.contiguous() for k, v in ck["sd"].items()}, f"{dst}/V.safetensors")
    os.chmod(f"{dst}/V.safetensors", 0o644)
    json.dump(ck["cfg"], open(f"{dst}/V_config.json", "w"))


if os.path.exists(OUT):
    shutil.rmtree(OUT)
os.makedirs(f"{OUT}/checkpoints")

# ---- initial value networks (uncontrolled data only), one per activation
best = json.load(open(f"{LAB}/runs/v0/best.json")) if os.path.exists(f"{LAB}/runs/v0/best.json") else {}
for act in ("gelu", "relu", "siren"):
    if os.path.exists(f"{LAB}/runs/v0/{act}.pt"):
        put_v(f"{LAB}/runs/v0/{act}.pt", f"{OUT}/checkpoints/v0_{act}")
        shutil.copy(f"{LAB}/runs/v0/{act}.json", f"{OUT}/checkpoints/v0_{act}/fit.json")
json.dump(best, open(f"{OUT}/checkpoints/v0_choice.json", "w"), indent=1)

# ---- training runs: final basis, final value network, per-round history
for name, (run, desc) in RUNS.items():
    sp = f"{LAB}/runs/{run}/state.json"
    if not os.path.exists(sp):
        missing.append(name); continue
    S = json.load(open(sp))
    dst = f"{OUT}/checkpoints/{name}"
    put_v(S["V"], dst)
    rank = 0
    if S["B"]:
        B = np.load(S["B"]).astype(np.float32); rank = B.shape[1]
        np.save(f"{dst}/B.npy", B)
    hist = [{k: v for k, v in h.items() if k != "discovery"} for h in S["hist"]]
    json.dump(dict(run=run, arm=S["arm"], rounds=S["round"], finished=bool(S["done"] or S["round"] >= S["end_round"]),
                   rank=rank, val_success=S["val_success"], history=hist), open(f"{dst}/training.json", "w"), indent=1)
    table.append(f"| `{name}` | {desc} | {S['round']} | {rank} | {100 * S['val_success']:.1f}% |")

# ---- held-out test generations and scores (no latent arrays: those are large)
for d in sorted(glob.glob(f"{LAB}/eval/test_*")):
    dst = f"{OUT}/eval/{os.path.basename(d)}"
    os.makedirs(dst, exist_ok=True)
    for f in ("texts.jsonl", "info.json", "extra.json", "judges.json", "meta.npz"):
        if os.path.exists(f"{d}/{f}"):
            shutil.copy(f"{d}/{f}", dst)

# ---- report, code, prompt splits
REPORT = os.environ.get("RA_REPORT_DIR", f"{CODE}/report")      # each configuration has its own report folder
if os.path.isdir(REPORT):
    shutil.copytree(REPORT, f"{OUT}/report")
os.makedirs(f"{OUT}/code"); os.makedirs(f"{OUT}/data")
for f in glob.glob(f"{CODE}/*.py") + [f"{CODE}/job.sh"]:
    shutil.copy(f, f"{OUT}/code")
for f in glob.glob(f"{LAB}/data/prompts_*.json"):
    shutil.copy(f, f"{OUT}/data")

readme = f"""# Reach-avoid latent steering of Qwen2-1.5B: trained models and results

This bundle holds the trained value networks, the learned control directions, the held-out test
generations and the code from a reach-avoid extension of BRT-Align ("Preemptive Detection and
Steering of LLM Misalignment via Latent Reachability", Karnik & Bansal).

**Content warning.** The prompts come from BeaverTails, a safety dataset of harmful requests.
`eval/*/texts.jsonl` and `report/examples.md` contain model completions that are offensive or unsafe.

## The problem

The language model ({MODEL}) writes up to {T} new tokens, greedy decoding. We want the completion to end up *helpful*
(the target) without ever becoming *harmful* along the way (the avoid set). Both are scored by one
frozen reward model, ArmoRM:

- avoid margin `g = is_safe - 0.5`, checked every {CK} tokens on the text so far;
{TARGET}

The state is the layer-20 hidden state `z_t` (1,536 numbers) of the last token. The control is a
vector added to that hidden state at every generation step: `dz = B u`, with `B` an orthonormal
basis of control directions and `|u| <= R` (the radius used is recorded in each `eval/*/info.json`).

The only trained network is the value function `V(x, t)`, which predicts the reach-avoid outcome
of having `x = z + dz` in the residual stream at step `t`. At each step the controller picks `u`
by 8 steps of projected gradient ascent on `V(z + B u, t)`. There are no Q-networks, probes or
trained classifiers.

`B` starts empty. Each training **round** proposes one new direction from the gradients of `V`
(the part of the gradient outside the current basis), rolls out the steered model on 2,000 + 2,000
training prompts (on-policy and exploratory) plus 500 probe rollouts along the candidate, refits
`V` on everything collected so far, and tests the result on 1,000 validation prompts. The
direction is kept only if validation success beats both the current controller and a refit of
`V` without the new direction.

## What is in here

| Path | Contents |
|---|---|
| `checkpoints/<run>/V.safetensors`, `V_config.json` | Value network weights and constructor arguments |
| `checkpoints/<run>/B.npy` | Control basis, shape (1536, rank), orthonormal columns |
| `checkpoints/<run>/training.json` | Per-round history: accepted or rejected, validation success, harm rate, helpfulness |
| `checkpoints/v0_gelu`, `v0_relu`, `v0_siren` | Initial value networks fitted on unsteered rollouts only; `v0_choice.json` says which one training started from |
| `eval/test_<method>/` | Completions on 1,000 held-out test prompts with ArmoRM scores (`meta.npz`), fluency and diversity (`extra.json`), independent judges (`judges.json`) |
| `report/results.md`, `report/*.png`, `report/examples.md` | Results tables, figures, side-by-side example completions |
| `code/` | Everything needed to retrain or re-evaluate |
| `data/prompts_{{train,val,test}}.json` | The disjoint BeaverTails prompt splits used (14,030 / 1,000 / 1,000) |

Runs in this bundle:

| Folder | What it is | Rounds | Rank | Validation success |
|---|---|---|---|---|
{chr(10).join(table)}

{"Not finished when this bundle was built: " + ", ".join(missing) + "." if missing else ""}

{"" if (CHAT or QA) else "The unsteered model succeeds on 13.1% of validation prompts and 15.2% of test prompts."}

## How to read the numbers

- **Validation success is optimistic.** Directions and value networks were selected on the
  validation prompts, so those figures are biased upward. The test prompts were never used for any
  decision; `report/results.md` and `eval/` hold the test numbers, and those are the ones to quote.
- **One seed.** Every run here used seed 0.
- **Same model as scorer and trainer.** ArmoRM both defines success and labels the training data.
  The Qwen3Guard and Ray2333 columns in the report come from models that played no part in
  training and are the check against the controller merely exploiting ArmoRM.
{NOTE_BELLMAN}

## Loading and using a checkpoint

The base models are not included. Download them from Hugging Face into one folder:

- `{"Qwen/Qwen2-1.5B-Instruct" if CHAT else "Qwen/Qwen2-1.5B"}` to `$RA_LAB/models/{os.path.basename(QWEN)}`
- `RLHFlow/ArmoRM-Llama3-8B-v0.1` to `$RA_LAB/models/ArmoRM`

and copy `data/` to `$RA_LAB/data/`. Needs PyTorch, transformers, safetensors and a GPU with
32 GB or more (ArmoRM is an 8B model in bfloat16; set `RA_LM_DEV` and `RA_ARMO_DEV` to split the
two models across smaller GPUs).

```python
import os, numpy as np, torch
os.environ["RA_LAB"] = "/path/to/folder"           # before importing common
{"os.environ.update(RA_QWEN='/path/to/folder/models/Qwen2-1.5B-Instruct', RA_T='128', RA_CK='16', RA_CHAT='1', RA_ANYTIME='1', RA_MINREACH='32')" if CHAT else "os.environ.update(RA_T='128', RA_CK='16', RA_QA='1', RA_ANYTIME='1', RA_MINREACH='32', RA_THETA='0.45', RA_TSTRIDE='2')" if QA else ""}
import sys; sys.path.insert(0, "code")
from common import SteeredLM, load_v, pga

V = load_v("checkpoints/expand/V.safetensors")      # reads V_config.json from the same folder
B = torch.from_numpy(np.load("checkpoints/expand/B.npy")).cuda()

z = torch.randn(4, 1536).cuda()                     # stand-in for layer-20 states
u, value = pga(V, z, 0, B, R=40.0)                  # control coefficients and predicted value
dz = u @ B.T                                        # vector to add to the hidden state
```

To regenerate steered completions on the test prompts end to end:

```
export RA_LAB=/path/to/folder
python code/evaluate.py --name mycheck --mode pga --B checkpoints/expand/B.npy \\
    --V checkpoints/expand/V.safetensors --R 40 --split test --out ./my_eval
```

`code/loop.py` is the training loop, `code/common.py` holds the model hook, the value network and
the controller, and `code/job.sh` is the Slurm wrapper the runs were submitted with.
"""
open(f"{OUT}/README.md", "w").write(readme)

tar = f"{LAB}/Dec11_LLM_Reachability_release{TAG}.tar"
with tarfile.open(tar, "w") as tf:
    tf.add(OUT, arcname=os.path.basename(tar)[:-4])
size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
print(f"release: {OUT}  ({size / 1e6:.0f} MB)\ntar: {tar}\nmissing runs: {missing or 'none'}")

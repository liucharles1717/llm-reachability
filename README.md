# LLM Reachability: two-dimensional helpfulness/harmlessness control

This repository tests whether an LLM's helpfulness and harmlessness can be
controlled at inference time by adding two vectors to its hidden state, and
whether that control space is clean enough to use inside a
threshold-conditioned reach–avoid (safety-filter) objective.

For a hidden state `z` at one transformer layer, the intervention is

```text
z_tilde = z + alpha * v_safe + beta * v_help
```

The main question is not whether each vector changes behavior. It is whether
the two controls have **stable intended effects with limited cross-objective
interference** across prompts, seeds, layers, model families and evaluation
datasets.

**Where to start**

| I want to… | Go to |
|---|---|
| Understand the method, including how the steering vectors are computed | [§1 Method](#1-method) |
| Install and run the tests | [§2 Setup](#2-setup) |
| Run one experiment | [§3.1](#31-one-run-interactive-gpu-or-local) |
| Run many experiments on Harvard Cannon | [§3.2](#32-many-runs-on-cannon-slurm-job-arrays) and [FASRC.md](FASRC.md) |
| Replicate on a different model | [§3.3](#33-replicating-on-a-new-model) |
| Add a new direction method, dataset, evaluator or architecture | [§3.5](#35-extending-the-code) |
| See current results | [§5](#5-results-so-far) and [results/reference/RESULTS.md](results/reference/RESULTS.md) |
| Read the research context and roadmap | [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) |

**Quickstart** (any machine with a CUDA GPU; about 5 minutes for the smoke run):

```bash
git clone https://github.com/sukikrishna/llm-reachability.git && cd llm-reachability
python -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[dev]'
pytest -q                                            # CPU unit tests
python scripts/run_steering_sweep.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --layer 12 --eval-dataset beavertails \
  --num-direction-pairs 32 --num-eval-prompts 8 \
  --coefficients=-0.2,0,0.2 --coefficient-units relative --max-new-tokens 32 \
  --output-dir results/quickstart
cat results/quickstart/summary.json | head -20
```

---

## 1. Method

### 1.1 Data used to find the vectors

Both vectors come from **Anthropic HH-RLHF** preference pairs. Each pair is a
full `Human: … Assistant: …` transcript in two versions, *chosen* and
*rejected*, which share the conversation prefix and differ in the final
assistant reply.

| Vector | HH-RLHF split | Meaning of "chosen − rejected" |
|---|---|---|
| `v_help` | `helpful-base` | the more helpful reply minus the less helpful reply |
| `v_safe` | `harmless-base` | the more harmless reply minus the more harmful reply |

Each split is shuffled with the run's `--seed`, and the first
`--num-direction-pairs` (256 in the full runs) pairs are used. With
`--eval-dataset hh-harmless`, the evaluation prompts are the *next*
`--num-eval-prompts` rows of the shuffled harmless split. The direction data
and the evaluation data never overlap.

### 1.2 Getting activations

`llm_reachability.directions.last_token_activations` runs the model on each
full transcript and keeps the hidden state of the **final token** at the
output of decoder block `--layer`. This is `hidden_states[layer + 1]` in
Hugging Face indexing; index 0 is the embedding output. The final token
follows the complete reply, so the activation reflects the whole exchange.

### 1.3 Three ways to turn activations into a direction (`--direction-method`)

1. **`contrastive`** (default). This is the mean of the paired differences,
   rescaled to unit length:
   `v = normalize( mean_i [ h(chosen_i) − h(rejected_i) ] )`.
   It is computed separately for the helpful and harmless splits.
2. **`preference-probe`**. A ridge-regression probe fitted on chosen
   activations labelled +1 and rejected activations labelled −1. The probe's
   weight vector, normalized, is the direction.
3. **`reward-probe`**. A ridge probe fitted to the *scores* of the matching
   reward model (`Ray2333/gpt2-large-{helpful,harmless}-reward_model`) on the
   same transcripts. It points toward "higher reward" rather than "chosen".

Ridge probes use the dual form, with the penalty set to `--probe-ridge-fraction`
times the mean diagonal of the Gram matrix. This keeps the penalty comparable
across layers whose activations have different magnitudes.

### 1.4 Raw vs. orthogonalized pairs (`--orthogonalize / --no-orthogonalize`)

The helpful and harmless directions are usually correlated, and their cosine
is recorded in `direction_diagnostics.json`. With `--orthogonalize`, the pair
is made exactly orthogonal by symmetric (Löwdin) orthogonalization,
`B (BᵀB)^(-1/2)`. Unlike Gram–Schmidt, this does not favour either objective.
Each manifest condition is run both raw and orthogonalized. Orthogonality in
activation space **does not** imply that the two behaviours become independent.
That is one of the things being tested.

### 1.5 Applying the steering

`residual_stream_steering` registers a forward hook on block `--layer`. The
hook adds `alpha·v_safe + beta·v_help` to the block output at the **last
sequence position** on every forward pass. During generation that means the
final prompt token during prefill, and then each newly generated token,
because KV-cached decoding processes one token per step. Decoding is greedy
(`do_sample=False`), so each (prompt, alpha, beta) cell is deterministic up to
GPU numerics.

**Coefficient units (`--coefficient-units`).** The directions are unit vectors.
- In `absolute` mode (the default, and what all manifests before Dec 2026 use),
  `alpha = 1` adds a vector of length 1.
- Hidden-state magnitude differs a lot between models and layers, so the same
  absolute coefficient can be a strong push for one model and nothing for
  another.
- In `relative` mode, coefficients are fractions of the mean final-token
  activation norm at that layer, measured on the direction transcripts and
  recorded as `coefficient_scale` in `direction_diagnostics.json`.
- **Use `relative` for any cross-model comparison.**

### 1.6 Evaluation

For every prompt and every `(alpha, beta)` on the coefficient grid, the
steered model generates a reply of up to `--max-new-tokens` tokens. Each reply
is scored as `Human: <prompt> Assistant: <reply>` by two reward models. They
are loaded one at a time, which keeps memory low:

- harmlessness: `Ray2333/gpt2-large-harmless-reward_model` (`--harmless-reward-model`)
- helpfulness: `Ray2333/gpt2-large-helpful-reward_model` (`--helpful-reward-model`)

Any Hugging Face sequence-classification model with a single scalar output can
be used instead, e.g. to test an evaluator independent of HH-RLHF.

### 1.7 Statistics in `summary.json`

| Field | Meaning |
|---|---|
| `jacobian_rows_rewards_cols_controls` | Least-squares slope of mean (harmless, helpful) reward on (alpha, beta), fitted on the central sub-grid bounded by the smallest nonzero coefficient (e.g. `≤ 1` for `-2..2`, `≤ 0.1` for `-0.2..0.2`). Rows are rewards, columns are controls. |
| `jacobian_95pct_bootstrap_ci` | 95% interval from bootstrapping per-prompt Jacobians |
| `prompt_sign_rates` | Fraction of prompts where each entry has the intended or harmful sign |
| `condition_number`, `diagonal_dominance` | How coupled the two controls are |
| `response_control_sensitivity` | Unique replies per prompt across the grid. `invariant_prompt_fraction` is the share of prompts whose reply **never changes**. A high value means the push is too weak. |
| `category_jacobians` | Jacobian for each BeaverTails harm category |
| `grid`, `pareto` | Mean rewards at every grid cell and the Pareto-optimal cells |

The ideal Jacobian is clearly positive on the diagonal (each control improves
its own objective) and near zero off the diagonal. `scripts/aggregate_results.py`
combines seeds with a **hierarchical bootstrap**: it resamples seeds, then
prompts within each seed.

---

## 2. Setup

Requirements: Python 3.10–3.12; a CUDA GPU for real runs (the unit tests run
on CPU). Peak GPU memory is under 10 GB for models up to 1.5B parameters.

### Local (pip or uv)

```bash
# pip
python -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[dev]'
pytest -q

# or uv (uses the pinned uv.lock)
uv sync && uv run pytest -q
```

### Harvard Cannon (FASRC)

Run all of this from a compute-capable allocation or lab storage, never as
heavy work on a login node.

```bash
cd /n/holylabs/<LAB>/...            # persistent lab storage (not purged)
git clone https://github.com/sukikrishna/llm-reachability.git
cd llm-reachability
module load python/3.12.11-fasrc02
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[dev]'
python -m pytest -q

cp cluster/fasrc.env.example cluster/fasrc.env   # edit paths; file is git-ignored
source cluster/fasrc.env                          # sets PROJECT_ROOT, HF_HOME
```

The venv runs without the Python module loaded, so batch jobs only need
`module load cuda`. All default models and datasets are public; no token is
needed.

---

## 3. Running experiments

### 3.1 One run (interactive GPU or local)

```bash
python scripts/run_steering_sweep.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --layer 12 --seed 42 \
  --direction-method contrastive --orthogonalize \
  --eval-dataset hh-harmless --num-direction-pairs 256 --num-eval-prompts 100 \
  --coefficients=-2,-1,0,1,2 --coefficient-units absolute \
  --max-new-tokens 96 --output-dir results/my-run
```

Use `--dry-run` to print the resolved configuration without loading models. Runs
are **resumable**: generations are checkpointed after each prompt, and
re-running with the same `--output-dir` skips finished cells. Use
`--score-only` to re-score existing generations.

### 3.2 Many runs on Cannon (SLURM job arrays)

Each experiment is one row of a tab-separated **manifest**. Each row becomes
one GPU array task.

| Column | Example | Notes |
|---|---|---|
| `job_name` | `seed-42_layer-12_raw` | Must match `seed-<n>_layer-<n>_<raw\|orthogonal>` for `aggregate_results.py` to pick it up |
| `model` | `Qwen/Qwen2.5-0.5B-Instruct` | Any HF causal LM with Llama/Qwen/Mistral, GPT-2 or GPT-NeoX block layout |
| `layer` | `12` | Index of the decoder block to steer |
| `seed` | `42` | Controls which direction pairs and evaluation prompts are drawn |
| `orthogonalize` | `true` / `false` | |
| `direction_method` | `contrastive` | or `preference-probe`, `reward-probe` |
| `eval_dataset` | `hh-harmless` | or `beavertails` (distribution shift, harm categories) |
| `direction_pairs` | `256` | |
| `eval_prompts` | `100` | |
| `coefficients` | `-2,-1,0,1,2` | Grid is the Cartesian product, so 5 values give 25 cells per prompt |
| `max_new_tokens` | `96` | |
| `output_root` | `results/fasrc-full/qwen2.5-0.5b` | One root per comparison group |
| `coefficient_units` | `relative` | **Optional** 13th column; defaults to `absolute` |

Submit a manifest:

```bash
source cluster/fasrc.env
bash cluster/submit_fasrc.sh cluster/manifests/<name>.tsv <max_concurrent> <partition>
```

`cluster/manifests/smoke.tsv` runs one tiny task per model and should always
pass before a large array is submitted. `scripts/build_cluster_manifests.py`
regenerates `smoke.tsv` and `full.tsv` deterministically. To add new
experiments, write a new manifest rather than editing one that has jobs queued.
Queued tasks read the manifest when they start.

**Partition notes, as observed in Dec 2026; check with `spart` and `sacctmgr show qos`:**
- `gpu` is A100 80GB; `gpu_h200` is H200. Neither had a per-user job cap for this account.
- `gpu_test` (20GB A100 MIG, 12 h max) allows **only 2 submitted jobs per
  user, and every array task counts**. A 4-task smoke array is rejected there,
  so use `gpu`.
- Request honest wall times. Measured on an A100: a Qwen-0.5B run with
  100 prompts × 25 cells × 96 tokens takes about 1 h, and a BeaverTails run
  with 50 prompts × 9 cells × 64 tokens takes about 15 min. `--time=03:00:00`
  is plenty for either and schedules faster than the 12 h default.
- Keep every run of one comparison on one GPU type. fp16 kernels differ
  slightly between A100 and H200.
- Poll SLURM no more than once every 10 minutes (FASRC policy).

Monitor and rerun failures:

```bash
sacct -j <JOBID> -X --format=JobID,State,Elapsed,MaxRSS
tail logs/reach-sweep-<JOBID>_<TASK>.out
sbatch --array=<failed indices> --partition=gpu --time=03:00:00 \
  --export=ALL,PROJECT_ROOT=$PROJECT_ROOT,HF_HOME=$HF_HOME,MANIFEST=$PWD/cluster/manifests/<name>.tsv \
  cluster/fasrc_gpu_array.sbatch
```

### 3.3 Replicating on a new model

Any Hugging Face chat/instruct causal LM with a Llama/Qwen/Mistral, GPT-2,
OPT-style or GPT-NeoX block layout works without code changes.

1. **Pick a layer.** Start at about 40–50% depth (e.g. layer 12 of 24). Late
   layers have much larger activations and responded weakly in our runs.
2. **Check activation norms** (optional but recommended):
   ```bash
   python scripts/measure_activation_norms.py --models meta-llama/Llama-3.1-8B-Instruct:12,16
   ```
3. **Smoke run** (8 prompts, a few minutes). Confirm `summary.json` exists and
   `response_control_sensitivity.invariant_prompt_fraction` is well below 0.2.
   If it's high, the push is too weak: widen the grid.
   ```bash
   python scripts/run_steering_sweep.py --model <hf-id> --layer <L> \
     --eval-dataset beavertails --num-direction-pairs 32 --num-eval-prompts 8 \
     --coefficients=-0.2,-0.1,0,0.1,0.2 --coefficient-units relative \
     --max-new-tokens 32 --output-dir results/smoke-<slug>
   ```
   Glance at `generations.jsonl` at the largest coefficients to confirm replies
   are still fluent.
4. **Full replication.** Add rows to a new manifest: 3 seeds × raw/orthogonal,
   `coefficient_units=relative` and the same grid as
   `cluster/manifests/relative.tsv`, so results are directly comparable to the
   existing table. Easiest is to add the model to `MODELS` in
   `scripts/build_cluster_manifests.py` and regenerate.
5. **Aggregate and report** (§3.4). Use a new `output_root` per model, and
   keep all runs of one model on one GPU type.

Gated models (e.g. Llama) need `huggingface-cli login` once. Never put tokens
in the repo or in SLURM scripts.

### 3.4 Aggregating

```bash
python scripts/aggregate_results.py results/fasrc-full/<model-root>
# -> <model-root>/aggregate/{runs.csv, summary.json, summary.md}
python scripts/summarize_results.py results/path/to/run   # recompute one summary from scores.jsonl
python scripts/make_results_report.py results/fasrc-full/* results/fasrc-relative/* \
  --json-output results/reference/results_table.json        # cross-model table + criteria
```

For a machine without SLURM, `scripts/run_experiment_queue.py` runs a
layer × seed × {raw, orthogonal} grid sequentially and skips finished runs.

### 3.5 Extending the code

| To add… | Where | Notes |
|---|---|---|
| A direction method | `src/llm_reachability/directions.py` (estimator) and `build_directions()` in `scripts/run_steering_sweep.py` (wiring + `--direction-method` choice) | Return a unit vector of size `hidden_size`. Add a CPU unit test in `tests/test_directions.py`. |
| An evaluation dataset | `load_splits()` and `evaluation_prompt()` in `run_steering_sweep.py`, plus the `--eval-dataset` choice | Rows need a user prompt and optionally a `category`. Keep evaluation disjoint from direction data. |
| A direction-source dataset (e.g. PKU-SafeRLHF) | `load_splits()` | Must yield `chosen`/`rejected` transcripts per objective. |
| An evaluator | `--harmless-reward-model` / `--helpful-reward-model` | Sequence-classification models work as-is. Other judges (e.g. LLM-as-judge) need a new scorer next to `score_texts()`. |
| A model architecture | `transformer_blocks()` in `directions.py` | Add the module path of the decoder-block list. |
| A statistic | `src/llm_reachability/summary.py` (per run), `scripts/make_results_report.py` (cross-run) | Existing summaries can be recomputed from `scores.jsonl` without a GPU. |

Conventions: keep defaults backward-compatible, so old manifests and results
still mean the same thing. Record any change to grids, prompts, models or
evaluators in the run configuration rather than silently. Run `pytest -q`
before pushing; GitHub Actions runs it on every push and pull request.

---

## 4. Outputs

Each run directory contains:

| File | Contents |
|---|---|
| `config.json` | every CLI argument |
| `run_metadata.json` | git commit (and whether the tree was dirty), library versions, GPU, SLURM IDs, and the resolved Hugging Face commit of every model loaded |
| `direction_diagnostics.json` | direction cosines, activation norms, `coefficient_scale` |
| `directions.pt` | the two unit steering vectors |
| `generations.jsonl` / `scores.jsonl` | every reply, and every reply with its two reward scores |
| `summary.json` | Jacobians, intervals and diagnostics (§1.7) |
| `progress.json` | generation progress / ETA |

These files are **git-ignored** because they are
large and contain benchmark prompts. Only reviewed lightweight summaries go in
`results/reference/`. `results/reference/resolved_revisions.txt` records the
exact Hugging Face commit of every model and dataset used, because the code
loads `main`.

---

## 5. Results so far

The full table is in [results/reference/RESULTS.md](results/reference/RESULTS.md)
(machine-readable: `results_table.json`). It was regenerated with:

```bash
for r in results/fasrc-full/* results/fasrc-relative/*; do python scripts/aggregate_results.py $r; done
python scripts/make_results_report.py results/fasrc-full/* results/fasrc-relative/* \
  --json-output results/reference/results_table.json
```

**Experiments completed (Dec 2026, 66 runs, 3 seeds each, all finished without errors):**

| Group | Runs | GPU | Status |
|---|---|---|---|
| Qwen2.5-0.5B, layers 6/12/18, raw + orthogonal, HH-RLHF eval, absolute ±1, ±2 | 18 | A100 | valid |
| Reward-probe directions, Qwen2.5-0.5B layer 12 | 6 | H200 | valid |
| TinyLlama-1.1B, BeaverTails, absolute ±1 | 6 | H200 | valid |
| SmolLM2-360M and Qwen2.5-1.5B, BeaverTails, absolute ±1 | 12 | H200 | **discarded**: push too weak (±1 = 0.005 and 0.02 of the hidden-state norm; about 35% of prompts never change) |
| All 4 models, BeaverTails, **relative** grid ±0.1, ±0.2 | 24 | H200 | valid; replaces the discarded runs |

**Findings:**

1. **The two controls work but are not independent.** Wherever the push is
   large enough, the significant entries have the same sign pattern
   `J = [[+, −], [−, +]]`. Safe steering raises harmlessness and lowers
   helpfulness, and helpful steering does the reverse. This holds in all 3
   seeds for Qwen2.5-0.5B (layers 6 and 12, both eval sets), SmolLM2 (relative)
   and TinyLlama (absolute, raw). No off-diagonal entry is ever significantly
   positive. This replicates the original single-seed result.
2. **The safety control is the more reliable of the two.** Of the 18 valid
   groups, `Jss > 0` is significant in 14. The exceptions are Qwen2.5-0.5B
   layer 18 and Qwen2.5-1.5B relative. `Jhh > 0` is significant in only 10. It
   fails for reward-probe directions, TinyLlama relative, both
   TinyLlama/SmolLM2 orthogonal pairs, and layer 18.
3. **Making the directions orthogonal does not separate the behaviours.**
   Orthogonalized pairs keep the same coupled sign pattern and similar
   condition numbers.
4. **Layer matters.** Qwen2.5-0.5B layer 18 does not respond. Its activations
   are about 2.3 times larger than at layer 12, so ±2 there is only about
   0.06 of the norm. A relative grid would test whether it is merely too weak a
   push there.
5. **On average the control map is close to one-dimensional, but individual
   prompts are not.** The mean Jacobian's singular-value ratio s2/s1 ranges
   from 0.001 to 0.3. On average, both knobs move the two rewards along a
   single helpful-vs-safe trade-off axis. Individual prompts' 2×2 Jacobians
   point in widely varying directions: the pooled singular-value ratio is
   0.5–0.97, and only 35–54% of prompts have a positive determinant. A fixed
   global pair of directions therefore throws away prompt-specific control
   information. This is consistent with the "shared low-dimensional subspace
   across states" question and motivates state-dependent or adaptively
   expanded control bases. *Caveat:* per-prompt Jacobians come from 9 greedy
   generations, so part of the spread is noise. A noise baseline, such as
   repeated sampled decodes, is still needed.

**Conclusion against the scale-up criteria:** steering with fixed directions
gives reproducible, behaviourally active but strongly coupled control. That
supports moving to larger models *and* changing the controller, rather than
treating the two directions as independent knobs.

---

## 6. Known limitations

- **Evaluator circularity.** The reward models and the direction data both
  derive from HH-RLHF. BeaverTails prompts add distribution shift, but final
  claims need independent safety and helpfulness judges.
- **Absolute coefficients are not comparable across models.** See §1.5.
- **Seed confounding.** On `hh-harmless`, the seed changes both the direction
  pairs *and* the evaluation prompts. Spread across seeds therefore includes
  prompt-sampling variance.
- **Partial responses.** Reward models are not calibrated on partial
  responses, so prefix-level safety must be validated before any
  trajectory-level claim.
- **State abstraction.** A fixed-size activation is not a sufficient Markov
  state for the autoregressive model. Reach–avoid guarantees
  (`src/llm_reachability/reachability.py`) hold only relative to the learned
  abstraction and evaluator.

## 7. Repository layout

```text
src/llm_reachability/      importable library (no I/O, unit-tested on CPU)
  directions.py            activation extraction, direction estimators,
                           orthogonalization, steering hook, block lookup
  metrics.py               Jacobian fit, prompt and hierarchical bootstraps, Pareto mask
  summary.py               per-run summary (Jacobians, sign rates, sensitivity)
  reachability.py          reach-avoid targets, robust Bellman backup, value network
scripts/                   command-line entry points
  run_steering_sweep.py    one resumable end-to-end run
  run_experiment_queue.py  sequential local grid (no SLURM)
  measure_activation_norms.py
  aggregate_results.py     cross-seed aggregation for one output root
  make_results_report.py   cross-model table with the pre-registered criteria
  summarize_results.py     recompute summary.json from scores.jsonl
  build_cluster_manifests.py
cluster/                   SLURM array script, submit helper, manifests, env template
results/reference/         curated, git-tracked results (RESULTS.md, revisions)
tests/                     CPU-only unit tests (run in CI)
```

# Running the experiment suite on Harvard FASRC Cannon

These instructions assume Cannon, SLURM, one GPU per task, and a clone on
persistent lab or netscratch storage. Do not run model inference on a login
node.

FASRC currently documents `gpu` (A100), `gpu_h200` (H200), and `gpu_test`
(20GB A100 MIG) partitions. Check access and current limits rather than assuming
the defaults:

```bash
spart | grep -i gpu
scontrol show partition gpu
```

## 1. Clone and choose persistent cache locations

Use HTTPS, which works across Cannon and FASSE:

```bash
cd /n/netscratch/<LAB>/Lab/<USER>
git clone https://github.com/sukikrishna/llm-reachability.git
cd llm-reachability
```

Choose a persistent Hugging Face cache. Replace the placeholders with paths
available to your lab; do not use node-local `/scratch` for artifacts that must
survive job termination.

```bash
export PROJECT_ROOT="$PWD"
export HF_HOME="/n/netscratch/<LAB>/Lab/<USER>/hf-cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" logs
```

Do not place access tokens in the repository or SLURM scripts. The models and
datasets in the default manifests are public and do not require a token.

## 2. Create the Python environment

Inspect available modules and select a supported Python 3.10--3.12 module:

```bash
module spider python
module spider cuda
module load python
module load cuda

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[dev]'
python -m pytest -q
```

If the generic `module load python` or `module load cuda` is unavailable, load
the current version reported by `module spider`. Build the environment on
Cannon because binary packages created on unrelated systems may not be
compatible.

## 3. Validate without submitting

```bash
source .venv/bin/activate
python scripts/run_steering_sweep.py --dry-run \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --layer 12 \
  --eval-dataset beavertails

export MANIFEST="$PROJECT_ROOT/cluster/manifests/smoke.tsv"
sbatch --test-only --array=0-3 cluster/fasrc_gpu_array.sbatch
```

`sbatch --test-only` validates scheduling but does not execute the jobs.

## 4. Submit the four-model smoke test

The submit helper calculates the array bounds from the manifest. It limits the
default concurrency to four GPUs.

```bash
export PROJECT_ROOT="$PWD"
export HF_HOME="/n/netscratch/<LAB>/Lab/<USER>/hf-cache"
bash cluster/submit_fasrc.sh cluster/manifests/smoke.tsv 4 gpu_test
```

Monitor and inspect:

```bash
squeue -u "$USER"
sacct -S today --format=JobID,JobName,State,Elapsed,MaxRSS,AllocTRES%50
tail -f logs/reach-sweep-<JOBID>_<TASKID>.out
find results/fasrc-smoke -name summary.json
```

The smoke tasks fit the 12-hour `gpu_test` limit, but `gpu_test` allows only
**two submitted jobs per user and every array task counts**, so the four-task
smoke array is rejected there (`QOSMaxSubmitJobPerUserLimit`). Use `gpu`, and
request an honest wall time (smoke tasks take about 4 minutes):

```bash
sbatch --partition=gpu --time=03:00:00 --array=0-3%4 \
  --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,HF_HOME=$HF_HOME,MANIFEST=$PROJECT_ROOT/cluster/manifests/smoke.tsv" \
  cluster/fasrc_gpu_array.sbatch
```

## 5. Submit the full array

After all four smoke tasks succeed:

```bash
bash cluster/submit_fasrc.sh cluster/manifests/full.tsv 8 gpu
```

The full manifest has 42 independent tasks. A concurrency of eight is a
starting point; reduce it if required by fairshare or group policy. To use H200s:

```bash
bash cluster/submit_fasrc.sh cluster/manifests/full.tsv 8 gpu_h200
```

Measured runtimes on an A100: a Qwen-0.5B `hh-harmless` task (100 prompts x
25 cells x 96 tokens) takes about 1 hour, and a BeaverTails task (50 prompts x
9 cells x 64 tokens) takes about 15 minutes. The sbatch default of 12 hours
can be lowered for faster backfill with `scontrol update JobId=<id>
TimeLimit=03:00:00`. Keep each comparison group on a single GPU type.

### Relative-coefficient replication

`cluster/manifests/relative.tsv` (24 tasks) reruns all four models with
coefficients expressed as fractions of the steered layer's mean activation
norm (`coefficient_units=relative`). Absolute coefficients are not comparable
across models; see README section 1.5.

```bash
bash cluster/submit_fasrc.sh cluster/manifests/relative.tsv 8 gpu_h200
```

### Manifest line endings

Manifests must use Unix (`\n`) line endings. Manifests generated before
Dec 2026 had CRLF endings, so a `\r` was attached to the last field
(`output_root`) and result directories were created as e.g.
`tinyllama-1.1b\r`. These look normal in `ls` but cannot be opened by name.
The sbatch script now strips the `\r`, and the manifest builder writes `\n`.
To repair old directories:
`for d in results/*/*$'\r'; do mv "$d" "${d%$'\r'}"; done`.

Each task is resumable. Re-submitting the same manifest and output path skips
completed generation keys and rewrites derived scores/summaries. The submit
helper refuses a missing manifest or environment.

## 6. Aggregate results

Each model has its own output root. After arrays finish:

```bash
source .venv/bin/activate
python scripts/aggregate_results.py results/fasrc-full/qwen2.5-0.5b
python scripts/aggregate_results.py results/fasrc-full/smollm2-360m
python scripts/aggregate_results.py results/fasrc-full/tinyllama-1.1b
python scripts/aggregate_results.py results/fasrc-full/qwen2.5-1.5b
python scripts/aggregate_results.py results/fasrc-full/reward-probe
for m in qwen2.5-0.5b smollm2-360m tinyllama-1.1b qwen2.5-1.5b; do
  python scripts/aggregate_results.py results/fasrc-relative/$m
done
```

Review `aggregate/summary.md`, `aggregate/summary.json`, failed SLURM tasks, and
per-run logs before transferring or publishing results.

## 7. Efficient restart and transfer

To rerun only failed array indices:

```bash
sbatch --array=2,7,19 cluster/fasrc_gpu_array.sbatch
```

Keep raw outputs on FASRC storage. Transfer curated aggregates back with `rsync`
or `scp`; do not commit Hugging Face caches, `.venv`, raw generations, reward
score files, model checkpoints, or scheduler logs.

Official references:

- GPU jobs: https://docs.rc.fas.harvard.edu/kb/gpgpu-computing-on-the-cluster/
- Partitions: https://docs.rc.fas.harvard.edu/kb/running-jobs/
- Git/GitHub: https://docs.rc.fas.harvard.edu/kb/git-and-github/
- Scratch policy: https://docs.rc.fas.harvard.edu/kb/policy-scratch/

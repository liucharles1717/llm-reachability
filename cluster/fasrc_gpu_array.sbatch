#!/bin/bash
#SBATCH --job-name=reach-sweep
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

: "${PROJECT_ROOT:?Set PROJECT_ROOT to the cloned repository path before sbatch}"
: "${HF_HOME:?Set HF_HOME to a persistent cluster cache before sbatch}"
: "${MANIFEST:?Set MANIFEST to an absolute TSV manifest path before sbatch}"
: "${SLURM_ARRAY_TASK_ID:?Submit this script with --array}"

cd "$PROJECT_ROOT"

module load cuda
source .venv/bin/activate

export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

echo "host=$(hostname)"
echo "date=$(date --iso-8601=seconds)"
echo "python=$(python --version 2>&1)"
echo "manifest=$MANIFEST"
echo "task=$SLURM_ARRAY_TASK_ID"
nvidia-smi

line_number=$((SLURM_ARRAY_TASK_ID + 2))
row=$(sed -n "${line_number}p" "$MANIFEST")
row="${row%$'\r'}"   # tolerate CRLF manifests (a stray \r would end up in the last field)
if [[ -z "$row" ]]; then
  echo "No manifest row for task $SLURM_ARRAY_TASK_ID" >&2
  exit 2
fi

IFS=$'\t' read -r job_name model layer seed orthogonalize direction_method \
  eval_dataset direction_pairs eval_prompts coefficients max_new_tokens output_root \
  coefficient_units <<< "$row"
# Optional 13th manifest column; older manifests have 12 columns.
coefficient_units="${coefficient_units:-absolute}"

if [[ "$orthogonalize" == "true" ]]; then
  orthogonal_flag="--orthogonalize"
else
  orthogonal_flag="--no-orthogonalize"
fi

output_dir="$PROJECT_ROOT/$output_root/$job_name"
mkdir -p "$output_dir"

srun python scripts/run_steering_sweep.py \
  --model "$model" \
  --layer "$layer" \
  --seed "$seed" \
  --direction-method "$direction_method" \
  --eval-dataset "$eval_dataset" \
  --num-direction-pairs "$direction_pairs" \
  --num-eval-prompts "$eval_prompts" \
  --coefficients="$coefficients" \
  --max-new-tokens "$max_new_tokens" \
  --coefficient-units "$coefficient_units" \
  --output-dir "$output_dir" \
  --resume \
  "$orthogonal_flag"

echo "completed=$(date --iso-8601=seconds)"

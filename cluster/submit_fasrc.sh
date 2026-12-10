#!/bin/bash
set -euo pipefail

manifest=${1:-}
max_concurrent=${2:-4}
partition=${3:-gpu}

if [[ -z "$manifest" || ! -f "$manifest" ]]; then
  echo "Usage: bash cluster/submit_fasrc.sh MANIFEST [MAX_CONCURRENT] [PARTITION]" >&2
  exit 2
fi

: "${PROJECT_ROOT:?Export PROJECT_ROOT before submission}"
: "${HF_HOME:?Export HF_HOME before submission}"

mkdir -p "$PROJECT_ROOT/logs"
manifest=$(realpath "$manifest")
task_count=$(( $(wc -l < "$manifest") - 1 ))
if (( task_count < 1 )); then
  echo "Manifest contains no tasks: $manifest" >&2
  exit 2
fi
last_index=$((task_count - 1))

echo "Submitting $task_count tasks from $manifest"
echo "Partition: $partition; maximum concurrent tasks: $max_concurrent"

sbatch \
  --partition="$partition" \
  --array="0-${last_index}%${max_concurrent}" \
  --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,HF_HOME=$HF_HOME,MANIFEST=$manifest" \
  cluster/fasrc_gpu_array.sbatch

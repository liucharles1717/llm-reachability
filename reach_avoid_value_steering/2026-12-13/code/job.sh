#!/bin/bash
#SBATCH --account=hankyang_lab
#SBATCH --nodes=1 --ntasks=1
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/logs/%x_%j.out
# usage: sbatch [resources] job.sh "script.py args" ["script2.py args" ...]   (run in order, stop on first failure)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=$HOME/.conda/envs/hj_dqn/bin/python
CODE=$HOME/Fall2026/Dec11_LLM_Reachability
cd /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/runs
echo "== $(date) $(hostname) job $SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for c in "$@"; do
  echo "== $(date) :: $c"
  if ! $PY -I $CODE/$c; then
    # scripts are resumable: on a node fault, requeue (at most 3 restarts) instead of breaking the chain
    if [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
      echo "FAILED (will requeue, restart ${SLURM_RESTART_COUNT:-0}): $c"
      scontrol update JobId=$SLURM_JOB_ID ExcNodeList=$(hostname -s) 2>/dev/null
      scontrol requeue $SLURM_JOB_ID && sleep 60
    fi
    echo "FAILED: $c"; exit 1
  fi
done
echo "== $(date) all done"

#!/bin/bash
#SBATCH --job-name=bbo-probe
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%A_%a.out
# Barnard CPU array task for Probe P7 ($PROBE -> $PROBE_OUT). Resubmitting resumes.
source slurm/common.sh cpu
EXTRA_ARGS=()
if [[ ${SMOKE:-0} == 1 ]]; then
  EXTRA_ARGS+=(--smoke)
else
  if [[ ${ALLOW_MISSING_DEPS:-0} != 1 ]]; then
    EXTRA_ARGS+=(--strict_deps)
  fi
fi
python -m probe.run_probe --probe "$PROBE" --out "$PROBE_OUT" \
  --task "$SLURM_ARRAY_TASK_ID" --n_tasks "$N_TASKS" --workers "$SLURM_CPUS_PER_TASK" \
  "${EXTRA_ARGS[@]}"

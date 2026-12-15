#!/bin/bash
#SBATCH --job-name=bbo-probe
#SBATCH --account=p_neurasearch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Barnard CPU array task for dataset-expansion probe ($PROBE -> $PROBE_OUT). Resubmitting resumes.
source slurm/common.sh cpu
SMOKE_ARG=()
if [[ ${SMOKE:-0} == 1 ]]; then SMOKE_ARG=(--smoke); fi
python -m probe.run_probe --probe "$PROBE" --out "$PROBE_OUT" \
  --task "$SLURM_ARRAY_TASK_ID" --n_tasks "$N_TASKS" --workers "$SLURM_CPUS_PER_TASK" \
  --real_hpo_max "${REAL_HPO_MAX:-12}" "${SMOKE_ARG[@]}"

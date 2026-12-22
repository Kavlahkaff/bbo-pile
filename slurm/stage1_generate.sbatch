#!/bin/bash
#SBATCH --job-name=s1-generate
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-63
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Barnard. Stage-1 multi-D trajectory corpus -> $CORPUS. Resubmitting resumes atomically per function job.
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
source slurm/common.sh cpu

EXTRA_ARGS=()
if [[ ${SMOKE:-0} == 1 ]]; then
  EXTRA_ARGS+=(--smoke)
fi
if [[ ${ALLOW_MISSING_DEPS:-0} != 1 ]]; then
  EXTRA_ARGS+=(--strict_deps)
fi
if [[ -n ${DIMS:-} ]]; then
  EXTRA_ARGS+=(--dims "$DIMS")
fi
if [[ -n ${OPTS:-} ]]; then
  EXTRA_ARGS+=(--opts "$OPTS")
fi
if [[ -n ${N_TRAIN:-} ]]; then
  EXTRA_ARGS+=(--n_train "$N_TRAIN")
fi
if [[ -n ${GP_SEARCH:-} ]]; then
  EXTRA_ARGS+=(--gp_search "$GP_SEARCH")
fi

python -m datagen.generate_stage1 \
  --out "$CORPUS" \
  --task "$SLURM_ARRAY_TASK_ID" \
  --n_tasks "${N_TASKS:?submit with slurm/submit_stage1_data.sh}" \
  --workers "$SLURM_CPUS_PER_TASK" \
  --seeds_train "${SEEDS_TRAIN:-2}" \
  --seeds_eval "${SEEDS_EVAL:-3}" \
  "${EXTRA_ARGS[@]}"

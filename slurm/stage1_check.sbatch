#!/bin/bash
#SBATCH --job-name=s1-check
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Barnard. Stage-1 corpus completeness, zero BBOB leakage, per-dim SBS/winner shares, and BBOB extrapolation report.
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
source slurm/common.sh cpu

EXTRA_ARGS=()
if [[ ${SMOKE:-0} == 1 ]]; then
  EXTRA_ARGS+=(--smoke)
fi

python -m datagen.check_stage1 "$CORPUS" \
  --seeds_train "${SEEDS_TRAIN:-2}" \
  --seeds_eval "${SEEDS_EVAL:-3}" \
  --out "$WORK/check_report.json" \
  "${EXTRA_ARGS[@]}"

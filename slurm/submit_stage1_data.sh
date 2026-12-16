#!/bin/bash
# Barnard login node, repo root: Stage-1 generate -> check -> prepare (stage1_hybrid + stage1_noprefix).
# Uses an isolated workspace ($WORK) so legacy v3/v4 runs are never touched.
#
# Examples:
#   DRY=1 bash slurm/submit_stage1_data.sh
#   SMOKE=1 bash slurm/submit_stage1_data.sh
#   bash slurm/submit_stage1_data.sh
set -euo pipefail
[[ -f slurm/stage1_generate.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
mkdir -p logs

if [[ ${SMOKE:-0} == 1 ]]; then
  export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1_smoke}
  export N_TASKS=${N_TASKS:-2}
  GEN_TIME=${GEN_TIME:-00:30:00}
  CHK_TIME=${CHK_TIME:-00:15:00}
  PREP_TIME=${PREP_TIME:-00:30:00}
else
  export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
  export N_TASKS=${N_TASKS:-39}
  GEN_TIME=${GEN_TIME:-03:00:00}
  CHK_TIME=${CHK_TIME:-01:00:00}
  PREP_TIME=${PREP_TIME:-08:00:00}
fi

export CORPUS=${CORPUS:-$WORK/corpus}
export SEEDS_TRAIN=${SEEDS_TRAIN:-3}
export SEEDS_EVAL=${SEEDS_EVAL:-3}
export BEST_MODE=${BEST_MODE:-hybrid}
export BEST_MARGIN=${BEST_MARGIN:-0.20}
export MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-1536}
export BLOCK_SIZE=${BLOCK_SIZE:-$((MAX_SEQ_LENGTH + 1))}
export TOK_SAMPLE_LINES=${TOK_SAMPLE_LINES:-500}
export PREPARE_VARIANTS=${PREPARE_VARIANTS:-"stage1_hybrid stage1_noprefix"}

source slurm/env.sh

echo "Stage-1 Data Pipeline Plan:"
echo "  WORK             = $WORK"
echo "  CORPUS           = $CORPUS"
echo "  SMOKE            = ${SMOKE:-0}"
echo "  N_TASKS          = $N_TASKS (array 0-$((N_TASKS - 1)))"
echo "  SEEDS_TRAIN/EVAL = $SEEDS_TRAIN / $SEEDS_EVAL"
echo "  BEST_MODE/MARGIN = $BEST_MODE / $BEST_MARGIN"
echo "  MAX_SEQ_LENGTH   = $MAX_SEQ_LENGTH (BLOCK_SIZE=$BLOCK_SIZE, vocab=$(cat generate_training_data/vocab_size_stage1.txt))"
echo "  TOK_SAMPLE_LINES = $TOK_SAMPLE_LINES"
echo "  PREPARE_VARIANTS = $PREPARE_VARIANTS"
echo "  TIMES (g/c/p)    = $GEN_TIME / $CHK_TIME / $PREP_TIME"

if [[ ${DRY:-0} == 1 ]]; then
  echo "[DRY] would submit:"
  echo "  1) sbatch --export=ALL ${SBATCH_ARGS[*]} --array=0-$((N_TASKS - 1)) --time=$GEN_TIME slurm/stage1_generate.sbatch"
  echo "  2) sbatch --export=ALL ${SBATCH_ARGS[*]} --time=$CHK_TIME --dependency=afterok:<gen> slurm/stage1_check.sbatch"
  echo "  3) sbatch --export=ALL ${SBATCH_ARGS[*]} --time=$PREP_TIME --dependency=afterok:<chk> slurm/stage1_prepare.sbatch"
  echo "[NOTE] For Capella GPU pretraining, set TOKENS=4.8B explicitly (0.52 epoch on stage1_hybrid; 2.07 epochs on stage1_noprefix). Do NOT rely on slurm/env.sh's 2.4B default."
  exit 0
fi

g=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --array=0-$((N_TASKS - 1)) --time="$GEN_TIME" slurm/stage1_generate.sbatch)
g=${g%%;*}
c=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$CHK_TIME" --kill-on-invalid-dep=yes --dependency="afterok:$g" slurm/stage1_check.sbatch)
c=${c%%;*}
p=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$PREP_TIME" --kill-on-invalid-dep=yes --dependency="afterok:$c" slurm/stage1_prepare.sbatch)
p=${p%%;*}

echo "Submitted Stage-1 pipeline: generate=$g -> check=$c -> prepare=$p"
echo "Next on Capella (after multi-D rollout.py is ready): use TOKENS=4.8B explicitly (0.52 ep on stage1_hybrid, 2.07 ep on stage1_noprefix; do not use env.sh's 2.4B default)."

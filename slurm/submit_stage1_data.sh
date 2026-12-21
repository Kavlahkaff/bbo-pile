#!/bin/bash
# Barnard login node, repo root:
#   Stage-1 generate -> check -> companion switching -> shared tokenizer -> parallel variant prepares.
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
  SW_TIME=${SW_TIME:-00:20:00}
  PREP_TIME=${PREP_TIME:-00:30:00}
  VERIFY_TIME=${VERIFY_TIME:-00:15:00}
else
  export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
  export N_TASKS=${N_TASKS:-64}
  GEN_TIME=${GEN_TIME:-06:00:00}
  CHK_TIME=${CHK_TIME:-02:00:00}
  SW_TIME=${SW_TIME:-03:00:00}
  PREP_TIME=${PREP_TIME:-06:00:00}
  VERIFY_TIME=${VERIFY_TIME:-01:00:00}
fi
ARRAY_SPEC=${ARRAY_SPEC:-0-$((N_TASKS - 1))}

export CORPUS=${CORPUS:-$WORK/corpus}
export SWITCHING=${SWITCHING:-$WORK/switching}
export SEEDS_TRAIN=${SEEDS_TRAIN:-2}
export SEEDS_EVAL=${SEEDS_EVAL:-3}
export DIMS=${DIMS:-}
export OPTS=${OPTS:-}
export N_TRAIN=${N_TRAIN:-}
export GP_SEARCH=${GP_SEARCH:-long}
export SCRATCH_STRIDE=${SCRATCH_STRIDE:-5}
export MODE_STRIDE=${MODE_STRIDE:-5}
export TOK_SAMPLE_LINES=${TOK_SAMPLE_LINES:-500}
export PREPARE_VARIANTS=${PREPARE_VARIANTS:-"s1_base s1_noprefix s1_mode s1_mode_ls s1_switch s1_switch_ls"}

source slurm/env.sh

echo "Stage-1 Data Pipeline Plan:"
echo "  WORK             = $WORK"
echo "  CORPUS           = $CORPUS"
echo "  SWITCHING        = $SWITCHING"
echo "  SMOKE            = ${SMOKE:-0}"
echo "  N_TASKS          = $N_TASKS (generate array=$ARRAY_SPEC, switching array=0-$((N_TASKS - 1)))"
echo "  SEEDS_TRAIN/EVAL = $SEEDS_TRAIN / $SEEDS_EVAL (GP_SEARCH=$GP_SEARCH)"
echo "  STRIDES          = scratch=$SCRATCH_STRIDE, mode=$MODE_STRIDE (vocab=$(cat generate_training_data/vocab_size_stage1.txt))"
echo "  PREPARE_VARIANTS = $PREPARE_VARIANTS (submitted in parallel)"
echo "  TIMES (g/c/s/p/v)= $GEN_TIME / $CHK_TIME / $SW_TIME / $PREP_TIME / $VERIFY_TIME"

if [[ ${DRY:-0} == 1 ]]; then
  echo "[DRY] would submit:"
  echo "  1) generate  : sbatch --array=$ARRAY_SPEC --time=$GEN_TIME slurm/stage1_generate.sbatch"
  echo "  2) check     : sbatch --time=$CHK_TIME --dependency=afterok:<gen> slurm/stage1_check.sbatch"
  echo "  3) switching : sbatch --array=0-$((N_TASKS - 1)) --time=$SW_TIME --dependency=afterok:<chk> slurm/stage1_switching.sbatch"
  echo "  4) tokenizer : sbatch --time=00:15:00 --dependency=afterok:<chk> TOK_ONLY=1 slurm/stage1_prepare.sbatch"
  for v in $PREPARE_VARIANTS; do
    echo "  5) prepare   : sbatch --time=$PREP_TIME --dependency=afterok:<sw>:<tok> PREPARE_VARIANTS=$v slurm/stage1_prepare.sbatch"
  done
  echo "  6) verify    : sbatch --time=$VERIFY_TIME --dependency=afterok:<prep_all> slurm/stage1_verify.sbatch"
  exit 0
fi

g=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --array="$ARRAY_SPEC" --time="$GEN_TIME" slurm/stage1_generate.sbatch)
g=${g%%;*}
c=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$CHK_TIME" --kill-on-invalid-dep=yes --dependency="afterok:$g" slurm/stage1_check.sbatch)
c=${c%%;*}
s=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --array=0-$((N_TASKS - 1)) --time="$SW_TIME" --kill-on-invalid-dep=yes --dependency="afterok:$c" slurm/stage1_switching.sbatch)
s=${s%%;*}
t=$(sbatch --parsable --export=ALL,TOK_ONLY=1 "${SBATCH_ARGS[@]}" --job-name="s1-tok" --cpus-per-task=2 --mem=8G --time="00:15:00" --kill-on-invalid-dep=yes --dependency="afterok:$c" slurm/stage1_prepare.sbatch)
t=${t%%;*}

prep_ids=()
prep_nums=()
for v in $PREPARE_VARIANTS; do
  dep="afterok:$t"
  if [[ $v == *switch* ]]; then dep="afterok:$s:$t"; fi
  p=$(sbatch --parsable --export=ALL,TOK_ONLY=0,PREPARE_VARIANTS="$v" "${SBATCH_ARGS[@]}" --job-name="s1-prep-$v" --time="$PREP_TIME" --kill-on-invalid-dep=yes --dependency="$dep" slurm/stage1_prepare.sbatch)
  p=${p%%;*}
  prep_ids+=("$v=$p")
  prep_nums+=("$p")
done

prep_dep=$(IFS=:; echo "${prep_nums[*]}")
vjob=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$VERIFY_TIME" --kill-on-invalid-dep=yes --dependency="afterok:$prep_dep" slurm/stage1_verify.sbatch)
vjob=${vjob%%;*}

echo "Submitted Stage-1 pipeline:"
echo "  generate=$g (array=$ARRAY_SPEC) -> check=$c -> switching=$s, tokenizer=$t"
echo "  prepares: ${prep_ids[*]}"
echo "  verify  : $vjob -> \$WORK/dataset_inspection.md & dataset_verification.json"

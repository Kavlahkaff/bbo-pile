#!/bin/bash
# Barnard login node, repo root: data of the GP imitation experiments (report_gp_diagnosis.md section 5, GUIDE.md).
#   1. augment: extra teacher data from the existing corpus (draws, length scales, runs with mistakes) -> $GP_EXTRAS
#   2. prepare: export + tokenize every variant of VARIANTS, after 1.
# Then on Capella: CORPUS_VERSION=v4 RUNS="..." bash slurm/submit_gpu.sh (see GUIDE.md). DRY=1 only lists.
set -euo pipefail
[[ -f slurm/augment.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
export CORPUS_VERSION=${CORPUS_VERSION:-v4}
source slurm/env.sh
mkdir -p logs
export VARIANTS=${VARIANTS:-"log_marker_shuf log_marker_ksamp log_marker_dart log_marker_ls log_marker_imit"}
n=$(ls "$CORPUS"/traj_*.jsonl 2>/dev/null | wc -l)
[[ $n -gt 0 ]] || { echo "no corpus in $CORPUS" >&2; exit 1; }
tasks=$(( n < 39 ? n : 39 ))
if [[ ${DRY:-0} == 1 ]]; then echo "would augment $n corpus files in $tasks tasks -> $GP_EXTRAS, then prepare $VARIANTS"; exit 0; fi
if [[ $(ls "$GP_EXTRAS"/extras_*.jsonl 2>/dev/null | wc -l) -eq $n ]]; then
  echo "extras complete: $GP_EXTRAS"; AFTER=""
else
  AFTER=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --array=0-$((tasks - 1)) slurm/augment.sbatch); AFTER=${AFTER%%;*}
  echo "augment=$AFTER"
fi
AFTER=$AFTER bash slurm/submit_prepare.sh

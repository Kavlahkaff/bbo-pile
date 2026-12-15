#!/bin/bash
# Barnard login node, repo root: export + tokenize. VARIANTS="log_marker" selects; existing data is skipped. AFTER=<jobid> waits for that job.
set -euo pipefail
[[ -f slurm/prepare.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
source slurm/variants.sh
unset TEMP TEMP_FIRST TEMP_SWITCH SPLIT TAGS
mkdir -p logs
default_vars="log log_marker"
[[ ${CORPUS_VERSION:-v3} == v4 ]] && default_vars="log_marker_clean log_marker_clean_inst"
for v in ${VARIANTS:-$default_vars}; do
  use "$v" qwen3_5M 2.4B 5e-3 0
  if [[ -e $DATA || -e $WORK/export/$NAME ]]; then echo "exists, skipped: $NAME"; continue; fi
  if [[ -n ${AFTER:-} ]]; then dep=(--kill-on-invalid-dep=yes --dependency="afterok:$AFTER"); else dep=(); fi
  echo "prepare $v=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --job-name="sel-prepare-$v" "${dep[@]}" slurm/prepare.sbatch)"
done

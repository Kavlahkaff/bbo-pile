#!/bin/bash
# Barnard login node, repo root: export + tokenize. VARIANTS="..." selects (default log_marker), CORPUS_VERSION the corpus; existing data is skipped. AFTER=<jobid> waits for that job.
set -euo pipefail
[[ -f slurm/prepare.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
source slurm/variants.sh
unset TEMP TEMP_FIRST TEMP_SWITCH SPLIT TAGS
mkdir -p logs
FIRST=""                               # without a tokenizer, the first job makes it and the others wait for it (they share $TOK)
for v in ${VARIANTS:-log_marker}; do
  use "$v" qwen3_5M 2.4B 5e-3 0
  if [[ -e $DATA ]]; then echo "exists, skipped: $NAME"; continue; fi
  after=${AFTER:-}
  if [[ -n $FIRST ]]; then after=$FIRST; fi
  if [[ -n $after ]]; then dep=(--kill-on-invalid-dep=yes --dependency="afterok:$after"); else dep=(); fi
  j=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --job-name="sel-prepare-$v" "${dep[@]}" slurm/prepare.sbatch); j=${j%%;*}
  echo "prepare $v=$j"
  if [[ -z $FIRST && ! -f $TOK/tokenizer.model ]]; then FIRST=$j; fi
done

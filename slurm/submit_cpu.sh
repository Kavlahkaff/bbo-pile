#!/bin/bash
# Barnard login node, repo root: generate -> check -> prepare both variants (each only if the previous one succeeded).
set -euo pipefail
[[ -f slurm/generate.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
mkdir -p logs
export CORPUS_VERSION=${CORPUS_VERSION:-v3}
source slurm/env.sh
export N_TASKS=39                      # odd, so every task holds both families
g=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --array=0-$((N_TASKS - 1)) slurm/generate.sbatch); g=${g%%;*}
c=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --kill-on-invalid-dep=yes --dependency=afterok:$g slurm/check.sbatch); c=${c%%;*}
echo "CORPUS_VERSION=$CORPUS_VERSION generate=$g check=$c"
AFTER=$c bash slurm/submit_prepare.sh
echo "then on Capella: CORPUS_VERSION=$CORPUS_VERSION bash slurm/submit_gpu.sh"

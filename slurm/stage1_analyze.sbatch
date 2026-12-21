#!/bin/bash
#SBATCH --job-name=s1-analyze
#SBATCH --account=p_neurasearch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Capella/Barnard. Summarizes finished Stage-1 rollouts against teacher baselines -> $REPORTS/$RUN.txt & .json.
set -euo pipefail
source slurm/common.sh gpu

MANIFEST="$WORK/export/$VARIANT/manifest.json"
MAN_ARG=(); [[ -f $MANIFEST ]] && MAN_ARG=(--manifest "$MANIFEST")

python -m evaluation.analyze_stage1 \
  --corpus "$CORPUS" \
  --rollouts "$ROLLOUTS/${RUN}_*.jsonl" \
  "${MAN_ARG[@]}" \
  --out "$REPORTS/$RUN.txt"

#!/bin/bash
#SBATCH --job-name=s1-analyze
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Barnard. Summarizes finished Stage-1 rollouts against teacher baselines -> $REPORTS/$RUN.txt & .json.
set -euo pipefail
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
_RUN=${RUN:-}
_ROLLOUTS=${ROLLOUTS:-}
_REPORTS=${REPORTS:-}
source slurm/common.sh cpu
export RUN=${_RUN:-${VARIANT}_${MODEL}_${TOKENS}_lr${LR}_s${MODEL_SEED}}
export ROLLOUTS=${_ROLLOUTS:-$WORK/rollouts_stage1}
export REPORTS=${_REPORTS:-$WORK/reports_stage1}

mkdir -p "$REPORTS"
MANIFEST="$WORK/export/$VARIANT/manifest.json"
MAN_ARG=(); [[ -f $MANIFEST ]] && MAN_ARG=(--manifest "$MANIFEST")

python -m evaluation.analyze_stage1 \
  --corpus "$CORPUS" \
  --rollouts "$ROLLOUTS/${RUN}_[0-9]*.jsonl" \
  "${MAN_ARG[@]}" \
  --out "$REPORTS/$RUN.txt"

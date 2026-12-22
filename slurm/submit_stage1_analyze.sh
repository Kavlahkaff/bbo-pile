#!/bin/bash
# Barnard login node, repo root, after Stage-1 rollouts finish on Capella:
#   Submits CPU analysis jobs (evaluation/analyze_stage1.py) -> $REPORTS/$RUN.txt & .json.
#
# Examples:
#   WORK_OVERRIDE=/data/horse/ws/luth474h-fmbo/stage1_v1 SMOKE=1 DRY=1 bash slurm/submit_stage1_analyze.sh
#   WORK_OVERRIDE=/data/horse/ws/luth474h-fmbo/stage1_v1 SMOKE=1 bash slurm/submit_stage1_analyze.sh
#   TIER=1 bash slurm/submit_stage1_analyze.sh
#   FORCE=1 TIER=1 bash slurm/submit_stage1_analyze.sh   # overwrite existing reports
set -euo pipefail
[[ -f slurm/stage1_analyze.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
mkdir -p logs

export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
export SLURM_ACCOUNT=${SLURM_ACCOUNT:-p_neurasearch}
SBATCH_ARGS=(--account="$SLURM_ACCOUNT")
if [[ -n ${SLURM_PARTITION:-} ]]; then SBATCH_ARGS+=(--partition="$SLURM_PARTITION"); fi
if [[ -n ${SLURM_QOS:-} ]]; then SBATCH_ARGS+=(--qos="$SLURM_QOS"); fi

if [[ ${SMOKE:-0} == 1 ]]; then
  export WORK=${WORK_OVERRIDE:-/data/horse/ws/luth474h-fmbo/stage1_v1_smoke}
  export CORPUS=$WORK/corpus
  DEFAULT_RUNS="s1_base qwen3_30M 50M 1e-3 0
s1_noprefix qwen3_30M 50M 1e-3 0
s1_mode qwen3_30M 50M 1e-3 0
s1_mode_ls qwen3_30M 50M 1e-3 0
s1_switch qwen3_30M 50M 1e-3 0
s1_switch_ls qwen3_30M 50M 1e-3 0"
else
  case "${TIER:-1}" in
    1)
      DEFAULT_RUNS="s1_base qwen3_30M 11.0B 1e-3 0
s1_base qwen3_30M 11.0B 1e-3 1
s1_mode qwen3_30M 11.0B 1e-3 0
s1_mode qwen3_30M 11.0B 1e-3 1
s1_mode_ls qwen3_30M 11.6B 1e-3 0
s1_mode_ls qwen3_30M 11.6B 1e-3 1
s1_switch qwen3_30M 12.8B 1e-3 0
s1_switch qwen3_30M 12.8B 1e-3 1
s1_switch_ls qwen3_30M 13.6B 1e-3 0
s1_switch_ls qwen3_30M 13.6B 1e-3 1"
      ;;
    1B)
      DEFAULT_RUNS="s1_base qwen3_80M 11.0B 5e-4 0
s1_base qwen3_80M 11.0B 5e-4 1
s1_mode_ls qwen3_80M 11.6B 5e-4 0
s1_mode_ls qwen3_80M 11.6B 5e-4 1
s1_switch qwen3_80M 12.8B 5e-4 0
s1_switch qwen3_80M 12.8B 5e-4 1
s1_switch_ls qwen3_80M 13.6B 5e-4 0
s1_switch_ls qwen3_80M 13.6B 5e-4 1"
      ;;
    2)
      DEFAULT_RUNS="s1_noprefix qwen3_30M 11.0B 1e-3 0
s1_noprefix qwen3_30M 11.0B 1e-3 1
s1_base qwen3_5M 6.0B 5e-3 0
s1_base qwen3_5M 6.0B 5e-3 1
s1_switch_ls qwen3_5M 6.6B 5e-3 0
s1_switch_ls qwen3_5M 6.6B 5e-3 1
s1_base qwen3_30M 11.0B 1e-3 2
s1_mode_ls qwen3_30M 11.6B 1e-3 2
s1_switch qwen3_30M 12.8B 1e-3 2
s1_switch_ls qwen3_30M 13.6B 1e-3 2"
      ;;
    *)
      echo "unknown TIER=${TIER} (use 1, 1B, 2, or set RUNS=...)" >&2; exit 1 ;;
  esac
fi

ANALYZE_TIME=${ANALYZE_TIME:-01:00:00}

while read -r -a r; do
  [[ ${#r[@]} == 5 ]] || continue
  export VARIANT=${r[0]} MODEL=${r[1]} TOKENS=${r[2]} LR=${r[3]} MODEL_SEED=${r[4]}
  export RUN="${VARIANT}_${MODEL}_${TOKENS}_lr${LR}_s${MODEL_SEED}"
  export ROLLOUTS="$WORK/rollouts_stage1"
  export REPORTS="$WORK/reports_stage1"

  if [[ ${DRY:-0} != 1 && ! -e $ROLLOUTS/${RUN}_0.jsonl ]]; then
    echo "skipped $RUN: no rollouts in $ROLLOUTS"
    continue
  fi
  if [[ ${FORCE:-0} != 1 && -e $REPORTS/$RUN.txt ]]; then
    echo "kept $REPORTS/$RUN.txt (set FORCE=1 to recompute)"
    continue
  fi

  if [[ ${DRY:-0} == 1 ]]; then
    echo "[DRY] analyze $RUN -> $REPORTS/$RUN.txt (time=$ANALYZE_TIME)"
    continue
  fi

  mkdir -p "$REPORTS"
  a=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$ANALYZE_TIME" --job-name="s1-an-$RUN" slurm/stage1_analyze.sbatch </dev/null); a=${a%%;*}
  echo "$RUN: analyze=$a"
done < <(tr ';' '\n' <<< "${RUNS:-$DEFAULT_RUNS}" | sed '/^ *$/d')

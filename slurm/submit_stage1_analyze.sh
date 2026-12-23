#!/bin/bash
# Barnard login node, repo root, after Stage-1 rollouts finish on Capella:
#   Submits CPU analysis jobs (evaluation/analyze_stage1.py) -> $REPORTS/$RUN.txt & .json.
#
# Examples:
#   WORK_OVERRIDE=/data/horse/ws/luth474h-fmbo/stage1_v1 SMOKE=1 DRY=1 bash slurm/submit_stage1_analyze.sh
#   WORK_OVERRIDE=/data/horse/ws/luth474h-fmbo/stage1_v1 SMOKE=1 bash slurm/submit_stage1_analyze.sh
#   TIER=1 bash slurm/submit_stage1_analyze.sh
#   FORCE=1 TIER=1 bash slurm/submit_stage1_analyze.sh   # overwrite existing reports
#   WAIT_HOURS=6 TIER=1 bash slurm/submit_stage1_analyze.sh          # idle waiter (polls every 5m, max 6h) -> dependent Tier 1 analysis
#   POLL=0 WAIT_HOURS=6 TIER=1 bash slurm/submit_stage1_analyze.sh   # pure 6h idle sleep -> dependent Tier 1 analysis
#   AFTER=<jobid> TIER=1 bash slurm/submit_stage1_analyze.sh         # queue analysis depending on an existing Barnard job
set -euo pipefail
[[ -f slurm/stage1_analyze.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
mkdir -p logs

if [[ -n ${WAIT_HOURS:-} && -n ${AFTER:-} ]]; then
  echo "cannot set both WAIT_HOURS and AFTER" >&2; exit 1
fi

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
DEP_TYPE=${DEP_TYPE:-afterok}
export ROLLOUTS="$WORK/rollouts_stage1"
export REPORTS="$WORK/reports_stage1"

PENDING_ROWS=()
PENDING_NAMES=()

while read -r -a r; do
  [[ ${#r[@]} == 5 ]] || continue
  run="${r[0]}_${r[1]}_${r[2]}_lr${r[3]}_s${r[4]}"

  if [[ ${DRY:-0} != 1 && -z ${WAIT_HOURS:-} && -z ${AFTER:-} && ! -e $ROLLOUTS/${run}_0.jsonl ]]; then
    echo "skipped $run: no rollouts in $ROLLOUTS"
    continue
  fi
  if [[ ${FORCE:-0} != 1 && -e $REPORTS/$run.txt ]]; then
    echo "kept $REPORTS/$run.txt (set FORCE=1 to recompute)"
    continue
  fi

  PENDING_ROWS+=("${r[*]}")
  PENDING_NAMES+=("$run")
done < <(tr ';' '\n' <<< "${RUNS:-$DEFAULT_RUNS}" | sed '/^ *$/d')

if (( ${#PENDING_ROWS[@]} == 0 )); then
  echo "nothing to submit"
  exit 0
fi

AFTER_ID=${AFTER:-}
if [[ -n ${WAIT_HOURS:-} ]]; then
  [[ -f slurm/stage1_wait.sbatch ]] || { echo "missing slurm/stage1_wait.sbatch" >&2; exit 1; }
  export WAIT_HOURS
  export POLL=${POLL:-1}
  export POLL_INTERVAL=${POLL_INTERVAL:-300}
  export SETTLE_SECONDS=${SETTLE_SECONDS:-60}
  export REQUIRE_COMPLETE=${REQUIRE_COMPLETE:-0}
  if [[ ${SMOKE:-0} == 1 ]]; then
    export EXPECTED_SHARDS=${EXPECTED_SHARDS:-4}
    export EXPECTED_LINES=${EXPECTED_LINES:-1656}
  else
    export EXPECTED_SHARDS=${EXPECTED_SHARDS:-8}
    export EXPECTED_LINES=${EXPECTED_LINES:-$((34500 * ${ROLLOUT_SEEDS:-1}))}
  fi
  export WAIT_SECONDS=$(awk -v h="$WAIT_HOURS" 'BEGIN { s = int(h * 3600 + 0.5); if (s < 1) s = 1; print s }')
  export WAIT_RUNS="${PENDING_NAMES[*]}"
  limit_seconds=$((WAIT_SECONDS + SETTLE_SECONDS + 900))
  wait_time=${WAIT_TIME:-$(awk -v s="$limit_seconds" 'BEGIN {
    d = int(s / 86400); s %= 86400;
    h = int(s / 3600);  s %= 3600;
    m = int(s / 60);    sec = s % 60;
    if (d > 0) printf "%d-%02d:%02d:%02d", d, h, m, sec;
    else printf "%02d:%02d:%02d", h, m, sec;
  }')}
  wait_label=${TIER:-1}
  if [[ ${SMOKE:-0} == 1 ]]; then wait_label=smoke; fi

  if [[ ${DRY:-0} == 1 ]]; then
    echo "[DRY] wait slurm/stage1_wait.sbatch (WAIT_HOURS=$WAIT_HOURS time=$wait_time poll=$POLL interval=${POLL_INTERVAL}s runs=${#PENDING_NAMES[@]} shards=$EXPECTED_SHARDS lines=$EXPECTED_LINES)"
    AFTER_ID="<wait>"
  else
    w=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$wait_time" --job-name="s1-wait-$wait_label" slurm/stage1_wait.sbatch </dev/null); w=${w%%;*}
    echo "wait=$w (WAIT_HOURS=$WAIT_HOURS, time=$wait_time, poll=$POLL, watching ${#PENDING_NAMES[@]} runs)"
    AFTER_ID=$w
  fi
fi

DEP_ARGS=()
if [[ -n $AFTER_ID ]]; then
  DEP_ARGS=(--kill-on-invalid-dep=yes --dependency="${DEP_TYPE}:$AFTER_ID")
fi

for row in "${PENDING_ROWS[@]}"; do
  read -r -a r <<< "$row"
  export VARIANT=${r[0]} MODEL=${r[1]} TOKENS=${r[2]} LR=${r[3]} MODEL_SEED=${r[4]}
  export RUN="${VARIANT}_${MODEL}_${TOKENS}_lr${LR}_s${MODEL_SEED}"

  if [[ ${DRY:-0} == 1 ]]; then
    echo "[DRY] analyze $RUN -> $REPORTS/$RUN.txt (time=$ANALYZE_TIME${AFTER_ID:+ dep=${DEP_TYPE}:$AFTER_ID})"
    continue
  fi

  mkdir -p "$REPORTS"
  a=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$ANALYZE_TIME" --job-name="s1-an-$RUN" "${DEP_ARGS[@]}" slurm/stage1_analyze.sbatch </dev/null); a=${a%%;*}
  echo "$RUN: analyze=$a${AFTER_ID:+ (dep=${DEP_TYPE}:$AFTER_ID)}"
done

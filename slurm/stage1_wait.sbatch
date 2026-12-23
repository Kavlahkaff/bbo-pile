#!/bin/bash
#SBATCH --job-name=s1-wait
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=06:15:00
#SBATCH --output=logs/%x-%j.out
# Barnard. Minimal-resource idle waiter so Stage-1 analysis jobs can be queued
# with --dependency=afterok:<wait_job_id> while Capella rollouts finish.
#
# Modes:
#   POLL=1 (default, when WAIT_RUNS is set): sleeps in POLL_INTERVAL (300s) steps up to
#          WAIT_HOURS (default 6), exiting early once all runs reach EXPECTED_SHARDS & EXPECTED_LINES
#          (plus SETTLE_SECONDS=60s flush buffer). If WAIT_HOURS elapses first, logs status and
#          exits 0 (unless REQUIRE_COMPLETE=1) so finished runs are still analyzed.
#   POLL=0 (or WAIT_RUNS unset): pure idle sleep for WAIT_HOURS, then exits 0.
set -euo pipefail
shopt -s nullglob

WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
ROLLOUTS=${ROLLOUTS:-$WORK/rollouts_stage1}
WAIT_HOURS=${WAIT_HOURS:-6}
WAIT_SECONDS=${WAIT_SECONDS:-$(awk -v h="$WAIT_HOURS" 'BEGIN { s = int(h * 3600 + 0.5); if (s < 1) s = 1; print s }')}
POLL=${POLL:-1}
POLL_INTERVAL=${POLL_INTERVAL:-300}
SETTLE_SECONDS=${SETTLE_SECONDS:-60}
EXPECTED_SHARDS=${EXPECTED_SHARDS:-8}
EXPECTED_LINES=${EXPECTED_LINES:-34500}
REQUIRE_COMPLETE=${REQUIRE_COMPLETE:-0}
WAIT_RUNS=${WAIT_RUNS:-}

echo "[$(date '+%F %T')] s1-wait started on $(hostname) (job=${SLURM_JOB_ID:-local})"
echo "  ROLLOUTS=$ROLLOUTS"
echo "  WAIT_SECONDS=$WAIT_SECONDS (WAIT_HOURS=$WAIT_HOURS) POLL=$POLL POLL_INTERVAL=${POLL_INTERVAL}s"

if [[ $POLL != 1 || -z $WAIT_RUNS ]]; then
  echo "[$(date '+%F %T')] Pure idle sleep for ${WAIT_SECONDS}s..."
  sleep "$WAIT_SECONDS"
  echo "[$(date '+%F %T')] Wait finished; releasing dependent analysis jobs."
  exit 0
fi

read -r -a RUN_LIST <<< "$WAIT_RUNS"
echo "  Watching ${#RUN_LIST[@]} runs (need shards>=$EXPECTED_SHARDS, lines>=$EXPECTED_LINES)"

check_runs() {
  local done_count=0
  local run shards lines
  local -a files
  for run in "${RUN_LIST[@]}"; do
    files=("$ROLLOUTS/${run}_"[0-9]*.jsonl)
    shards=${#files[@]}
    if (( shards > 0 )); then
      lines=$( (wc -l -- "${files[@]}" 2>/dev/null || true) | tail -n 1 | awk '{print $1}')
      lines=${lines:-0}
    else
      lines=0
    fi
    if (( shards >= EXPECTED_SHARDS && lines >= EXPECTED_LINES )); then
      done_count=$((done_count + 1))
    fi
    printf "    %-42s shards=%2d/%-2d lines=%6d/%-6d\n" \
      "$run" "$shards" "$EXPECTED_SHARDS" "$lines" "$EXPECTED_LINES"
  done
  READY_COUNT=$done_count
}

start_ts=$(date +%s)
deadline_ts=$((start_ts + WAIT_SECONDS))

while true; do
  now_ts=$(date +%s)
  READY_COUNT=0
  echo "[$(date '+%F %T')] Checking rollouts (elapsed=$((now_ts - start_ts))s / ${WAIT_SECONDS}s):"
  check_runs
  echo "  Ready: $READY_COUNT/${#RUN_LIST[@]}"

  if (( READY_COUNT >= ${#RUN_LIST[@]} )); then
    echo "[$(date '+%F %T')] All ${#RUN_LIST[@]} runs complete! Settling ${SETTLE_SECONDS}s before releasing analysis jobs..."
    sleep "$SETTLE_SECONDS"
    echo "[$(date '+%F %T')] Done; releasing dependent analysis jobs."
    exit 0
  fi

  remaining=$((deadline_ts - $(date +%s)))
  if (( remaining <= 0 )); then
    break
  fi
  step=$POLL_INTERVAL
  if (( remaining < step )); then
    step=$remaining
  fi
  if (( step < 1 )); then
    step=1
  fi
  sleep "$step"
done

echo "[$(date '+%F %T')] Wait window elapsed ($READY_COUNT/${#RUN_LIST[@]} runs complete)."
if [[ $REQUIRE_COMPLETE == 1 ]]; then
  echo "[$(date '+%F %T')] REQUIRE_COMPLETE=1: exiting non-zero to hold dependent analysis jobs." >&2
  exit 1
fi
echo "[$(date '+%F %T')] Releasing dependent analysis jobs for available rollouts."
exit 0

#!/bin/bash
# Check Stage-1 checkpoint, rollout shard, rollout line, and report completeness for a tier.
# Usage: TIER=1 bash slurm/check_stage1_runs.sh
set -euo pipefail

export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}

if [[ ${SMOKE:-0} == 1 ]]; then
  export WORK=${WORK_OVERRIDE:-/data/horse/ws/luth474h-fmbo/stage1_v1_smoke}
  EXPECTED_SHARDS=${EXPECTED_SHARDS:-4}
  EXPECTED_LINES=${EXPECTED_LINES:-1656}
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
      echo "unknown TIER=${TIER}" >&2; exit 1 ;;
  esac
  EXPECTED_SHARDS=${EXPECTED_SHARDS:-8}
  EXPECTED_LINES=${EXPECTED_LINES:-34500}
fi

while read -r -a r; do
  [[ ${#r[@]} == 5 ]] || continue
  run="${r[0]}_${r[1]}_${r[2]}_lr${r[3]}_s${r[4]}"
  ckpt=$(test -f "$WORK/checkpoints/stage1_v1/$run/final/lit_model.pth" && echo OK || echo MISS)
  shards=$( (find "$WORK/rollouts_stage1" -maxdepth 1 -name "${run}_[0-9]*.jsonl" 2>/dev/null || true) | wc -l | tr -d ' ')
  lines=$( (cat "$WORK/rollouts_stage1/${run}"_[0-9]*.jsonl 2>/dev/null || true) | wc -l | tr -d ' ')
  rep=$(test -f "$WORK/reports_stage1/$run.json" && echo OK || echo MISS)
  printf "%-40s ckpt=%-4s shards=%2d/%-2d lines=%6d/%-6d report=%s\n" \
    "$run" "$ckpt" "$shards" "$EXPECTED_SHARDS" "$lines" "$EXPECTED_LINES" "$rep"
done < <(tr ';' '\n' <<< "${RUNS:-$DEFAULT_RUNS}" | sed '/^ *$/d')

#!/bin/bash
# Barnard login node, repo root: launch Probe P7 -> afterany analysis + plots.
#   PROBES="P7_gen P7_bal" bash slurm/submit_probe.sh
#   SMOKE=1 PROBES="P7_gen P7_bal" bash slurm/submit_probe.sh
#   DRY=1 bash slurm/submit_probe.sh
set -euo pipefail
[[ -f slurm/probe_run.sbatch && -d probe ]] || { echo "run from the repo root" >&2; exit 1; }
source slurm/env.sh
mkdir -p logs

export SMOKE=${SMOKE:-0}
PROBE_ROOT=${PROBE_ROOT:-/data/horse/ws/luth474h-fmbo/dataset_probes}
if [[ $SMOKE == 1 ]]; then
  RUN_ID=${RUN_ID:-smoke_p7_$(date +%Y%m%d_%H%M%S)}
else
  RUN_ID=${RUN_ID:-probe_p7_$(date +%Y%m%d_%H%M%S)}
fi
export PROBE_OUT=${PROBE_OUT:-$PROBE_ROOT/$RUN_ID}
PROBES=${PROBES:-"P7_gen P7_bal"}

echo "PROBE_OUT=$PROBE_OUT (SMOKE=$SMOKE, PROBES=$PROBES)"
dep_ids=()
for p in $PROBES; do
  if [[ $SMOKE == 1 ]]; then
    n_tasks=2
    wall="00:15:00"
  else
    case "$p" in
      P7_gen) n_tasks=16; wall="00:45:00" ;;
      P7_bal) n_tasks=16; wall="00:45:00" ;;
      *) echo "unknown probe $p" >&2; exit 1 ;;
    esac
  fi
  export PROBE=$p N_TASKS=$n_tasks
  args=("${SBATCH_ARGS[@]}" --time="$wall" --array="0-$((n_tasks - 1))" --job-name="bbo-probe-$p")
  if [[ ${DRY:-0} == 1 ]]; then
    echo "would submit probe $p: n_tasks=$n_tasks time=$wall (${args[*]})"
    continue
  fi
  mkdir -p "$PROBE_OUT"
  jid=$(sbatch --parsable --export=ALL "${args[@]}" slurm/probe_run.sbatch </dev/null)
  jid=${jid%%;*}
  dep_ids+=("$jid")
  echo "probe $p: job=$jid (array 0-$((n_tasks - 1)), time=$wall)"
done

if [[ ${DRY:-0} == 1 ]]; then
  echo "would submit analyze+plots (afterany:${PROBES}) -> $PROBE_OUT/report"
  exit 0
fi

dep_str=$(IFS=:; echo "${dep_ids[*]}")
aid=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --dependency="afterany:$dep_str" \
  --job-name="bbo-probe-analyze" slurm/probe_analyze.sbatch </dev/null)
aid=${aid%%;*}
echo "analyze+plots: job=$aid (afterany:$dep_str) -> $PROBE_OUT/report"

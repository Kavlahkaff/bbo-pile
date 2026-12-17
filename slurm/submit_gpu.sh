#!/bin/bash
# Capella login node, repo root, after prepare: train -> rollouts. A run that has results (or was submitted) is skipped, so
# nothing is overwritten. Rollouts start when the training job ends for any reason and stop at once if it left no final model. DRY=1 only lists. RUNS="log_marker qwen3_5M 2.4B 5e-3 0;..." selects runs.
set -euo pipefail
[[ -f slurm/train.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
source slurm/variants.sh
unset TEMP TEMP_FIRST TEMP_SWITCH SPLIT TAGS
mkdir -p logs
checked=
while read -r -a r; do
  use "${r[@]}"
  found=
  for p in "$CKPT" "$REPORTS/$RUN.txt" "$WORK/submitted/$RUN" "$ROLLOUTS/${RUN}"_[0-9]*.jsonl; do
    if [[ -e $p ]]; then found=$p; break; fi
  done
  if [[ -n $found ]]; then echo "skipped $RUN: exists $found"; continue; fi
  for s in train valid; do [[ -f $DATA/$s/index.json ]] || { echo "no $DATA/$s/index.json, run prepare first" >&2; exit 1; }; done
  if [[ $checked != *" $NAME "* && ${LITDATA_POSIX_FAST:-1} != 0 ]]; then
    # litdata gives each of the 8 loader workers whole chunks and cuts all to the smallest; the share depends on the chunk sizes
    python3 - "$DATA/train/index.json" "$BLOCK_SIZE" "$BSZ" <<'PY' || { echo "nothing more submitted: see the share of $NAME above. Tokenize again, or set LITDATA_POSIX_FAST=0" >&2; exit 1; }
import json, sys
block_size, bsz = int(sys.argv[2]), int(sys.argv[3])
sizes = [c["dim"] // block_size for c in json.load(open(sys.argv[1]))["chunks"]]
total, w, prefix, load, n = sum(sizes), 0, 0, [0] * 8, [0] * 8
for x in sizes:
    while w < 7 and n[w] and prefix + x / 2 > (w + 1) * total / 8:
        w += 1
    load[w] += x; n[w] += 1; prefix += x
share = min(v for v in load if v) // bsz * bsz * sum(v > 0 for v in load) / total
print(f"the loader will use {share:.1%} of the train data")
sys.exit(share < 0.9)
PY
    checked+=" $NAME "
  fi
  # hours per 1B tokens (December logs: 5M 0.37, 30M 0.70, 80M 0.85), with half as much again plus 1 h as a margin
  case "$MODEL" in
    qwen3_80M) rate=0.85; def_rtime=04:00:00 ;;
    qwen3_30M) rate=0.70; def_rtime=02:00:00 ;;
    *)         rate=0.37; def_rtime=01:00:00 ;;
  esac
  limit=${TRAIN_TIME:-$(awk -v t="$TOKENS" -v r="$rate" 'BEGIN { u = t ~ /M$/ ? 1e-3 : 1; sub(/[BM]$/, "", t); printf "%02d:00:00", int(t * u * r * 1.5 + 1.999) }')}
  rtime=${ROLLOUT_TIME:-$def_rtime}
  if [[ ${DRY:-0} == 1 ]]; then echo "would submit $RUN (${SBATCH_ARGS[*]} train=$limit rollouts=$rtime)"; continue; fi
  mkdir -p "$WORK/submitted"; mkdir "$WORK/submitted/$RUN"       # blocks a second submission
  t=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$limit" --job-name="sel-train-$RUN" slurm/train.sbatch </dev/null); t=${t%%;*}
  b=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$rtime" --job-name="sel-rollouts-$RUN" --dependency=afterany:"$t" slurm/rollouts.sbatch </dev/null); b=${b%%;*}
  echo "$RUN: train=$t rollouts=$b"
done < <(runs)

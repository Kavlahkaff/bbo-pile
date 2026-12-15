#!/bin/bash
# Temperature sweep of trained runs; from the repo root.
#   TEMPS="0.5 0.7 0.85" SPLIT=val RUNS="..." bash slurm/submit_temp.sh rollouts
#   TEMPS="0.5 0.7" SPLIT=val TEMP_FIRST=1.0 TEMP_SWITCH=1 RUNS="..." bash slurm/submit_temp.sh rollouts
#   SLURM_ACCOUNT=p_scads_autoencodix DRY=1 bash slurm/submit_temp.sh rollouts
# then on Barnard, per temperature (using the same SPLIT / TEMP_FIRST / TEMP_SWITCH / TEMP):
#   SPLIT=val TEMP=0.7 bash slurm/submit_analyze.sh
set -euo pipefail
[[ -f slurm/rollouts.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
[[ ${1:-} == rollouts ]] || { echo "usage: bash slurm/submit_temp.sh rollouts" >&2; exit 1; }
source slurm/variants.sh
mkdir -p logs
export SPLIT=${SPLIT:-val}
export TEMP_FIRST=${TEMP_FIRST:-}
export TEMP_SWITCH=${TEMP_SWITCH:-0}
export TAGS=${TAGS:-"GP NM BEST"}                # random search does not depend on the question
for T in ${TEMPS:-0.5 0.7 0.85}; do
  while read -r -a r; do
    export TEMP=$T
    use "${r[@]}"
    if [[ ! -d $CKPT/final ]]; then echo "skipped $RUN: not trained"; continue; fi
    if [[ $SPLIT == val ]]; then
      case "$MODEL" in
        qwen3_5M)  def_shards=1 def_time=00:30:00 ;;
        qwen3_30M) def_shards=2 def_time=00:45:00 ;;
        *)         def_shards=2 def_time=01:00:00 ;;
      esac
    else
      def_shards=4
      case "$MODEL" in
        qwen3_5M)  def_time=01:00:00 ;;
        qwen3_30M) def_time=02:00:00 ;;
        *)         def_time=04:00:00 ;;
      esac
    fi
    shards=${SHARDS:-$def_shards}
    limit=${TIME:-$def_time}
    tag="T$T"; if [[ $TEMP_SWITCH != 0 && -n $TEMP_FIRST ]]; then tag="Tf${TEMP_FIRST}s${TEMP_SWITCH}_$tag"; fi
    args=("${SBATCH_ARGS[@]}" --time="$limit" --array="0-$((shards - 1))" --job-name="sel-$SPLIT-$tag-$RUN")
    if [[ ${DRY:-0} == 1 ]]; then
      echo "would submit $SPLIT $tag $RUN -> $ROLLOUTS (${args[*]})"
      continue
    fi
    echo "$SPLIT $tag $RUN -> $ROLLOUTS: $(sbatch --parsable --export=ALL "${args[@]}" slurm/rollouts.sbatch </dev/null)"
  done < <(runs)
done

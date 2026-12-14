#!/bin/bash
# Temperature sweep of trained runs; from the repo root.
#   TEMPS="0.5 0.7 0.85" SPLIT=val RUNS="..." bash slurm/submit_temp.sh rollouts
#   TEMPS="0.5 0.7" SPLIT=val TEMP_FIRST=1.0 TEMP_SWITCH=1 RUNS="..." bash slurm/submit_temp.sh rollouts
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
    tag="T$T"; [[ $TEMP_SWITCH != 0 && -n $TEMP_FIRST ]] && tag="Tf${TEMP_FIRST}s${TEMP_SWITCH}_$tag"
    echo "$SPLIT $tag $RUN -> $ROLLOUTS: $(sbatch --parsable --export=ALL --job-name="sel-$SPLIT-$tag-$RUN" slurm/rollouts.sbatch </dev/null)"
  done < <(runs)
done

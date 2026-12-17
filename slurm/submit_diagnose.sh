#!/bin/bash
# Why does the student miss the GP? (evaluation/diagnose_gp.py); from the repo root.
#   bash slurm/submit_diagnose.sh student   Capella/Alpha: the student's choices, for every run of RUNS and every checkpoint of STEPS
#   bash slurm/submit_diagnose.sh report    Barnard, when student is done: the real GP on the same histories, then the report
# STEPS="final" (default) or also intermediate checkpoints, as shares of the training: STEPS="0.2 0.5 0.8 final".
# DIAG_ARGS="--functions 100 --rosen 0" makes it smaller. DRY=1 only lists. Use the same RUNS and STEPS for both commands.
set -euo pipefail
[[ -f slurm/diagnose_gpu.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
export RUNS=${RUNS:-"log_marker qwen3_5M 2.4B 5e-3 0;log_marker qwen3_30M 2.4B 1e-3 0;log_marker qwen3_80M 2.4B 5e-4 0"}
source slurm/variants.sh
mkdir -p logs
DIAGS=""
while read -r -a r; do
  use "${r[@]}"
  for s in ${STEPS:-final}; do
    if [[ $s == final ]]; then
      STEP=final
    else                                # the saved checkpoint closest to this share of the training (saved after every tenth)
      STEP=$(ls "$CKPT" | grep '^step-' | awk -v s="$s" '{ n[NR] = substr($1, 6) + 0; f[NR] = $1 }
        END { b = 1; for (i = 1; i <= NR; i++) { d = n[i] - s * 10 * n[1]; d = d < 0 ? -d : d; if (i == 1 || d < m) { m = d; b = i } } print f[b] }')
    fi
    if [[ ! -f $CKPT/$STEP/lit_model.pth ]]; then echo "skipped $RUN $s: no $CKPT/$STEP"; continue; fi
    export STEP DIAG=$RUN; if [[ $s != final ]]; then DIAG+="@$STEP"; fi
    name="${r[0]}-${MODEL#qwen3_}-$TOKENS"; if [[ $MODEL_SEED != 0 ]]; then name+="-s$MODEL_SEED"; fi; if [[ $s != final ]]; then name+="@$s"; fi
    case "${1:-}" in
    student)
      args=("${SBATCH_ARGS[@]}" --time="${TIME:-03:00:00}" --array="0-$((${SHARDS:-4} - 1))" --job-name="sel-diagnose-$name")
      if [[ ${DRY:-0} == 1 ]]; then echo "would submit $CKPT/$STEP (${args[*]})"; continue; fi
      echo "$DIAG: $(sbatch --parsable --export=ALL "${args[@]}" slurm/diagnose_gpu.sbatch </dev/null)" ;;
    report)
      if [[ ! -e $WORK/diagnose/${DIAG}_0.jsonl ]]; then echo "skipped $DIAG: no results"; continue; fi
      DIAGS+="$name=$DIAG " ;;
    *) echo "usage: bash slurm/submit_diagnose.sh student|report" >&2; exit 1 ;;
    esac
  done
done < <(runs)
if [[ ${1:-} == report ]]; then
  [[ -n $DIAGS ]] || { echo "no results found" >&2; exit 1; }
  export DIAGS OUT=$WORK/reports/diagnose_$(date +%Y%m%d_%H%M%S).txt
  if [[ ${DRY:-0} == 1 ]]; then echo "would report $DIAGS-> $OUT"; exit 0; fi
  echo "report -> $OUT: $(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" slurm/diagnose_cpu.sbatch)"
fi

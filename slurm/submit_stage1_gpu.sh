#!/bin/bash
# Capella login node, repo root, after Stage-1 prepare on Barnard:
#   Submits Stage-1 training -> multi-D rollouts (afterany).
#   Run slurm/submit_stage1_analyze.sh on Barnard once rollouts finish (Capella is GPU-only).
#
# Examples:
#   DRY=1 TIER=1 bash slurm/submit_stage1_gpu.sh
#   SMOKE=1 bash slurm/submit_stage1_gpu.sh            # 50M smoke train + smoke rollout on all 6 variants
#   ROLLOUTS_ONLY=1 SMOKE=1 bash slurm/submit_stage1_gpu.sh  # submit rollouts only for already-trained checkpoints
#   TIER=1 bash slurm/submit_stage1_gpu.sh             # Core 30M 5-arm factorial (2 seeds each = 10 runs)
#   TIER=1B bash slurm/submit_stage1_gpu.sh            # 80M scaling on 4 core arms (2 seeds = 8 runs)
#   TIER=2 bash slurm/submit_stage1_gpu.sh             # s1_noprefix + 5M scaling + seed 2 (10 runs)
#   RUNS="s1_base qwen3_30M 11.0B 1e-3 0" bash slurm/submit_stage1_gpu.sh
set -euo pipefail
[[ -f slurm/stage1_train.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
mkdir -p logs

export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
export SLURM_ACCOUNT=${SLURM_ACCOUNT:-p_neurasearch}
SBATCH_ARGS=(--account="$SLURM_ACCOUNT")
if [[ -n ${SLURM_PARTITION:-} ]]; then SBATCH_ARGS+=(--partition="$SLURM_PARTITION"); fi
if [[ -n ${SLURM_QOS:-} ]]; then SBATCH_ARGS+=(--qos="$SLURM_QOS"); fi

export TEMP=${TEMP:-1.0}
export MODE_TEMP=${MODE_TEMP:-0.0}
export SCRATCH_STRIDE=${SCRATCH_STRIDE:-5}
export SAVE_CKPTS=${SAVE_CKPTS:-3}
export ROLLOUT_SEEDS=${ROLLOUT_SEEDS:-1}
export ROLLOUT_TAGS=${ROLLOUT_TAGS:-"GP BOBYQA TURBO NM BEST"}
_USER_ROLLOUT_BATCH=${ROLLOUT_BATCH:-}

if [[ ${SMOKE:-0} == 1 ]]; then
  export WORK=${WORK_OVERRIDE:-/data/horse/ws/luth474h-fmbo/stage1_v1_smoke}
  export CORPUS=$WORK/corpus
  DEFAULT_RUNS="s1_base qwen3_30M 50M 1e-3 0
s1_noprefix qwen3_30M 50M 1e-3 0
s1_mode qwen3_30M 50M 1e-3 0
s1_mode_ls qwen3_30M 50M 1e-3 0
s1_switch qwen3_30M 50M 1e-3 0
s1_switch_ls qwen3_30M 50M 1e-3 0"
  TRAIN_TIME_OVERRIDE=${TRAIN_TIME:-00:30:00}
  ROLLOUT_TIME_OVERRIDE=${ROLLOUT_TIME:-00:30:00}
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
  TRAIN_TIME_OVERRIDE=${TRAIN_TIME:-}
  ROLLOUT_TIME_OVERRIDE=${ROLLOUT_TIME:-}
fi

configure_variant() {
  export VARIANT=$1 MODEL=$2 TOKENS=$3 LR=$4 MODEL_SEED=$5
  export MODE_TOKENS=0 MODE_STRIDE=0 NATIVE_SCRATCH=0 MAX_SEQ_LENGTH=1536 BSZ=16
  case "$VARIANT" in
    s1_base|s1_noprefix) ;;
    s1_mode)
      export MODE_TOKENS=1 MODE_STRIDE=0 ;;
    s1_mode_ls)
      export MODE_TOKENS=1 MODE_STRIDE=0 NATIVE_SCRATCH=1 MAX_SEQ_LENGTH=2048 BSZ=12 ;;
    s1_switch)
      export MODE_TOKENS=1 MODE_STRIDE=5 ;;
    s1_switch_ls)
      export MODE_TOKENS=1 MODE_STRIDE=5 NATIVE_SCRATCH=1 MAX_SEQ_LENGTH=2048 BSZ=12 ;;
    *)
      echo "unknown Stage-1 variant: $VARIANT" >&2; exit 1 ;;
  esac
  export RUN="${VARIANT}_${MODEL}_${TOKENS}_lr${LR}_s${MODEL_SEED}"
  export DATA="$WORK/tokenized_dataset/stage1_v1/$VARIANT"
  export CKPT="$WORK/checkpoints/stage1_v1/$RUN"
  export ROLLOUTS="$WORK/rollouts_stage1"
  export REPORTS="$WORK/reports_stage1"
  if [[ -n $_USER_ROLLOUT_BATCH ]]; then
    export ROLLOUT_BATCH=$_USER_ROLLOUT_BATCH
  elif [[ $MODEL == qwen3_80M ]]; then
    export ROLLOUT_BATCH=64
  else
    export ROLLOUT_BATCH=128
  fi
}

while read -r -a r; do
  [[ ${#r[@]} == 5 ]] || continue
  configure_variant "${r[@]}"

  if [[ ${ROLLOUTS_ONLY:-0} == 1 ]]; then
    if [[ ${DRY:-0} != 1 && ! -f $CKPT/final/lit_model.pth ]]; then
      echo "skipped $RUN: no $CKPT/final/lit_model.pth"; continue
    fi
  else
    found=
    for p in "$CKPT" "$REPORTS/$RUN.txt" "$WORK/submitted_stage1/$RUN"; do
      if [[ -e $p ]]; then found=$p; break; fi
    done
    if [[ -n $found ]]; then echo "skipped $RUN: exists $found"; continue; fi

    for s in train valid; do
      if [[ ${DRY:-0} != 1 && ! -f $DATA/$s/index.json ]]; then
        echo "missing $DATA/$s/index.json — run Barnard stage1 prepare first" >&2; exit 1
      fi
    done
  fi

  # Capella timing calibrated from Dec 2026 Stage-1 logs (30M: 1.10 h/B @ seq=1536, 1.30 h/B @ seq=2048),
  # with 1.5x margin + 3h fixed buffer (52 full val passes + startup), capped at 48h walltime.
  case "$MODEL:$MAX_SEQ_LENGTH" in
    qwen3_80M:2048) rate=1.75; def_rtime=10:00:00 ;;
    qwen3_80M:*)    rate=1.45; def_rtime=10:00:00 ;;
    qwen3_30M:2048) rate=1.30; def_rtime=06:00:00 ;;
    qwen3_30M:*)    rate=1.10; def_rtime=06:00:00 ;;
    *:2048)         rate=0.75; def_rtime=04:00:00 ;;
    *)              rate=0.60; def_rtime=04:00:00 ;;
  esac
  if (( ROLLOUT_SEEDS > 1 )); then
    case "$MODEL" in
      qwen3_80M) def_rtime=18:00:00 ;;
      qwen3_30M) def_rtime=12:00:00 ;;
      *)         def_rtime=08:00:00 ;;
    esac
  fi
  limit=${TRAIN_TIME_OVERRIDE:-$(awk -v t="$TOKENS" -v r="$rate" 'BEGIN { u = t ~ /M$/ ? 1e-3 : 1; sub(/[BM]$/, "", t); h = int(t * u * r * 1.5 + 3.999); if (h > 48) h = 48; printf "%02d:00:00", h }')}
  rtime=${ROLLOUT_TIME_OVERRIDE:-$def_rtime}

  if [[ ${DRY:-0} == 1 ]]; then
    if [[ ${ROLLOUTS_ONLY:-0} == 1 ]]; then
      echo "[DRY] $RUN (rollouts only) | mode=$MODE_TOKENS(stride=$MODE_STRIDE) ls=$NATIVE_SCRATCH(stride=$SCRATCH_STRIDE) | rollouts=$rtime (seeds=$ROLLOUT_SEEDS batch=$ROLLOUT_BATCH)"
    else
      echo "[DRY] $RUN | seq=$MAX_SEQ_LENGTH bsz=$BSZ mode=$MODE_TOKENS(stride=$MODE_STRIDE) ls=$NATIVE_SCRATCH(stride=$SCRATCH_STRIDE) | train=$limit rollouts=$rtime (seeds=$ROLLOUT_SEEDS batch=$ROLLOUT_BATCH)"
    fi
    continue
  fi

  mkdir -p "$ROLLOUTS" "$REPORTS"
  if [[ ${ROLLOUTS_ONLY:-0} == 1 ]]; then
    b=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$rtime" --job-name="s1-ro-$RUN" slurm/stage1_rollouts.sbatch </dev/null); b=${b%%;*}
    echo "$RUN: rollouts=$b"
  else
    mkdir -p "$WORK/submitted_stage1"
    mkdir "$WORK/submitted_stage1/$RUN"
    t=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$limit" --job-name="s1-tr-$RUN" slurm/stage1_train.sbatch </dev/null); t=${t%%;*}
    b=$(sbatch --parsable --export=ALL "${SBATCH_ARGS[@]}" --time="$rtime" --job-name="s1-ro-$RUN" --dependency=afterany:"$t" slurm/stage1_rollouts.sbatch </dev/null); b=${b%%;*}
    echo "$RUN: train=$t -> rollouts=$b"
  fi
done < <(tr ';' '\n' <<< "${RUNS:-$DEFAULT_RUNS}" | sed '/^ *$/d')

#!/bin/bash
#SBATCH --job-name=s1-rollouts
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Capella. Multi-D Stage-1 closed-loop rollouts on test_id + test_bbob (including (4,100) extrap). Resumable.
set -euo pipefail
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
_RUN=${RUN:-}
_CKPT=${CKPT:-}
_ROLLOUTS=${ROLLOUTS:-}
source slurm/common.sh gpu
export RUN=${_RUN:-${VARIANT}_${MODEL}_${TOKENS}_lr${LR}_s${MODEL_SEED}}
export CKPT=${_CKPT:-$WORK/checkpoints/stage1_v1/$RUN}
export ROLLOUTS=${_ROLLOUTS:-$WORK/rollouts_stage1}
[[ -f $CKPT/final/lit_model.pth ]] || { echo "[FATAL] no final model in $CKPT: training failed" >&2; exit 1; }

EXTRA_ARGS=()
if [[ ${MODE_TOKENS:-0} == 1 ]]; then
  EXTRA_ARGS+=(--mode_tokens --mode_stride "${MODE_STRIDE:-0}" --mode_temp "${MODE_TEMP:-0.0}")
fi
if [[ ${NATIVE_SCRATCH:-0} == 1 ]]; then
  EXTRA_ARGS+=(--native_scratch --scratch_stride "${SCRATCH_STRIDE:-5}")
fi
if [[ ${SMOKE:-0} == 1 ]]; then
  EXTRA_ARGS+=(--smoke)
fi
if [[ -n ${ROLLOUT_N_EVAL:-} ]]; then
  EXTRA_ARGS+=(--n_eval "$ROLLOUT_N_EVAL")
fi

DEF_BATCH=128
if [[ ${MODEL:-} == qwen3_80M ]]; then DEF_BATCH=64; fi

python -m evaluation.rollout_stage1 \
  --checkpoint_dir "$CKPT/final" \
  --corpus "$CORPUS" \
  --splits ${ROLLOUT_SPLITS:-test_id test_bbob} \
  --tags ${ROLLOUT_TAGS:-GP BOBYQA TURBO NM BEST} \
  --seeds "${ROLLOUT_SEEDS:-1}" \
  --temperature "${TEMP:-1.0}" \
  --batch "${ROLLOUT_BATCH:-$DEF_BATCH}" \
  --shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT" \
  --output "$ROLLOUTS/${RUN}_$SLURM_ARRAY_TASK_ID.jsonl" \
  "${EXTRA_ARGS[@]}"

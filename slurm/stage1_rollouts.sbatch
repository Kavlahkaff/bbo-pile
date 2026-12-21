#!/bin/bash
#SBATCH --job-name=s1-rollouts
#SBATCH --account=p_neurasearch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Capella. Multi-D Stage-1 closed-loop rollouts on test_id + test_bbob (including (4,100) extrap). Resumable.
set -euo pipefail
source slurm/common.sh gpu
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

python -m evaluation.rollout_stage1 \
  --checkpoint_dir "$CKPT/final" \
  --corpus "$CORPUS" \
  --splits ${ROLLOUT_SPLITS:-test_id test_bbob} \
  --temperature "${TEMP:-1.0}" \
  --batch "${ROLLOUT_BATCH:-32}" \
  --shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT" \
  --output "$ROLLOUTS/${RUN}_$SLURM_ARRAY_TASK_ID.jsonl" \
  "${EXTRA_ARGS[@]}"

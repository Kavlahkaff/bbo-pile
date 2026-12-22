#!/bin/bash
#SBATCH --job-name=sel-rollouts
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Capella/Alpha. Closed-loop rollouts on the test/val functions. Resubmitting resumes.
source slurm/common.sh gpu
[[ -f $CKPT/final/lit_model.pth ]] || { echo "[FATAL] no final model in $CKPT: training failed" >&2; exit 1; }
BATCH_ARG=(); if [[ -n ${ROLLOUT_BATCH:-} ]]; then BATCH_ARG=(--batch "$ROLLOUT_BATCH"); fi
python -m evaluation.rollout --checkpoint_dir "$CKPT/final" "${MARKER_ARG[@]}" "${STUDENT_ARGS[@]}" --split "$SPLIT" --families $FAMILIES \
  --tags $TAGS --temperature "$TEMP" "${TEMP_SCHED_ARGS[@]}" "${BATCH_ARG[@]}" \
  --shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT" --output "$ROLLOUTS/${RUN}_$SLURM_ARRAY_TASK_ID.jsonl"

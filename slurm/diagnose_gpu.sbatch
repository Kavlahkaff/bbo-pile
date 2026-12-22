#!/bin/bash
#SBATCH --job-name=sel-diagnose
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Capella/Alpha. Choices of the student for evaluation/diagnose_gp.py -> $WORK/diagnose/$DIAG_<shard>.jsonl. Resubmitting resumes.
# $STEP and $DIAG come from submit_diagnose.sh
source slurm/common.sh gpu
python -m evaluation.diagnose_gp student --checkpoint_dir "$CKPT/$STEP" "${MARKER_ARG[@]}" "${STUDENT_ARGS[@]}" --gp_search "$GP_SEARCH" ${DIAG_ARGS:-} \
  --shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT" --output "$WORK/diagnose/${DIAG}_$SLURM_ARRAY_TASK_ID.jsonl"

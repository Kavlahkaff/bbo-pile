#!/bin/bash
#SBATCH --job-name=s1-switching
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-63
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Barnard. Companion switching trajectories (phase-hybrids + early error recovery) -> $SWITCHING.
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
export SWITCHING=${SWITCHING:-$WORK/switching}
source slurm/common.sh cpu

python -m datagen.generate_switching \
  --corpus "$CORPUS" \
  --out "$SWITCHING" \
  --winners_json "$WORK/check_report.json" \
  --gp_search "${GP_SEARCH:-long}" \
  --task "$SLURM_ARRAY_TASK_ID" \
  --n_tasks "${N_TASKS:?submit with slurm/submit_stage1_data.sh}" \
  --workers "$SLURM_CPUS_PER_TASK"

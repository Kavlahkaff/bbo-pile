#!/bin/bash
#SBATCH --job-name=sel-augment
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Barnard. Extra teacher data for the GP imitation variants (datagen/augment_gp.py) -> $GP_EXTRAS. Resubmitting resumes.
source slurm/common.sh cpu
python -m datagen.augment_gp --corpus "$CORPUS" --out "$GP_EXTRAS" --gp_search "$GP_SEARCH" \
  --task "$SLURM_ARRAY_TASK_ID" --n_tasks "$SLURM_ARRAY_TASK_COUNT" --workers "$SLURM_CPUS_PER_TASK"

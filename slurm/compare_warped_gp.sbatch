#!/bin/bash
#SBATCH --job-name=sel-warped-gp
#SBATCH --account=p_neurasearch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Barnard. Compare GP, rank-Gaussian warped GP, NM, dedup NM, and RS across all 6 families.
source slurm/common.sh cpu
mkdir -p "$WORK/reports"
python -m evaluation.compare_warped_gp --functions 200 --seeds 5 --workers "$SLURM_CPUS_PER_TASK" \
  --output "$WORK/reports/warped_gp_comparison.txt"

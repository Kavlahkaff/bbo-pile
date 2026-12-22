#!/bin/bash
#SBATCH --job-name=s1-verify
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Barnard. End-to-end Stage-1 dataset audit (corpus, switching, 6 exports, packed LitData chunks) + inspection dump.
set -euo pipefail
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
source slurm/common.sh cpu

VARIANTS=${PREPARE_VARIANTS:-"s1_base s1_noprefix s1_mode s1_mode_ls s1_switch s1_switch_ls"}
python -m datagen.verify_stage1_dataset \
  --work "$WORK" \
  --variants $VARIANTS \
  --out_json "$WORK/dataset_verification.json" \
  --out_md "$WORK/dataset_inspection.md"

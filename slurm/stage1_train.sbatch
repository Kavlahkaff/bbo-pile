#!/bin/bash
#SBATCH --job-name=s1-train
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# Capella. Trains $MODEL on Stage-1 LitData variant $VARIANT -> $CKPT.
set -euo pipefail
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
_RUN=${RUN:-}
_CKPT=${CKPT:-}
source slurm/common.sh gpu
export RUN=${_RUN:-${VARIANT}_${MODEL}_${TOKENS}_lr${LR}_s${MODEL_SEED}}
export CKPT=${_CKPT:-$WORK/checkpoints/stage1_v1/$RUN}
export LITDATA_POSIX_FAST=0

TOK=$WORK/tokenizer_stage1
VOCAB_SIZE=$(cat generate_training_data/vocab_size_stage1.txt)
SAVE_CKPTS=${SAVE_CKPTS:-3}
if [[ -z ${EVAL_COUNT:-} ]]; then
  if [[ ${SMOKE:-0} == 1 ]]; then EVAL_COUNT=4; else EVAL_COUNT=50; fi
fi

CFG_DIR=configs/generated/stage1_${RUN}
rm -rf "$CFG_DIR"
python configs/generate_configs.py \
  --base_path "$WORK" \
  --version stage1_v1 \
  --dataset "$VARIANT" \
  --models "$MODEL" \
  --tokens "$TOKENS" \
  --lrs "$LR" \
  --seeds "$MODEL_SEED" \
  --bsz "$BSZ" \
  --vocab_size "$VOCAB_SIZE" \
  --max_seq_length "$MAX_SEQ_LENGTH" \
  --pad_token_id 2 \
  --mask_until_token INIT \
  --packed \
  --prefix_loss all \
  --save_checkpoints "$SAVE_CKPTS" \
  --eval_count "$EVAL_COUNT" \
  --min_tokens_per_param 0 \
  --run_prefix "${VARIANT}_" \
  --out_dir "$CFG_DIR"

CFG=$(ls "$CFG_DIR"/*.yaml)
sed -i "s#^tokenizer_dir: .*#tokenizer_dir: $TOK#; s#^out_dir: .*#out_dir: $CKPT#" "$CFG"
LOGGER=(); [[ -n "${WANDB_API_KEY:-}" ]] || LOGGER=(--logger_name csv)
python open_optformer/training/pretrain.py "Qwen3-${MODEL#qwen3_}" --config "$CFG" "${LOGGER[@]}"

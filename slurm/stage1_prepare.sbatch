#!/bin/bash
#SBATCH --job-name=s1-prepare
#SBATCH --account=p_neurasearch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Barnard. Stage-1 export (stage1_hybrid + stage1_noprefix) -> tokenizer (vocab=1048, 500 lines) -> checks -> LitData.
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
source slurm/common.sh cpu

MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-1536}
BLOCK_SIZE=${BLOCK_SIZE:-$((MAX_SEQ_LENGTH + 1))}
BEST_MODE=${BEST_MODE:-hybrid}
BEST_MARGIN=${BEST_MARGIN:-0.20}
TOK_SAMPLE_LINES=${TOK_SAMPLE_LINES:-500}
PREPARE_VARIANTS=${PREPARE_VARIANTS:-"stage1_hybrid stage1_noprefix"}

TOK=$WORK/tokenizer_stage1
SYMBOLS=generate_training_data/tokenizer_symbols_stage1.txt
VOCAB_FILE=generate_training_data/vocab_size_stage1.txt
VOCAB_SIZE=$(cat "$VOCAB_FILE")

EXPORT_DIRS=()
for variant in $PREPARE_VARIANTS; do
  EXP=$WORK/export/$variant
  EXPORT_DIRS+=("$EXP")
  case "$variant" in
    stage1_hybrid)
      VAR_ARGS=(--marker --best_mode "$BEST_MODE" --best_margin "$BEST_MARGIN" --include_init_prefix --n_prefixes 2)
      ;;
    stage1_noprefix)
      VAR_ARGS=(--marker --best_mode "$BEST_MODE" --best_margin "$BEST_MARGIN" --n_prefixes 0)
      ;;
    stage1_family)
      VAR_ARGS=(--marker --best_mode family --include_init_prefix --n_prefixes 2)
      ;;
    *)
      echo "[FATAL] unknown Stage-1 prepare variant: $variant" >&2
      exit 1
      ;;
  esac
  echo "=== Exporting $variant -> $EXP ==="
  python generate_training_data/compile_traces.py \
    --corpus "$CORPUS" \
    --output_path "$EXP" \
    --max_seq_length "$MAX_SEQ_LENGTH" \
    --workers "$SLURM_CPUS_PER_TASK" \
    "${VAR_ARGS[@]}"
done

# Train Stage-1 SentencePiece tokenizer ONCE on 500 lines (vocabulary = 1041 user symbols + 3 meta + 4 chars = 1048)
if [[ ! -f $TOK/tokenizer.model ]]; then
  echo "=== Training Stage-1 tokenizer (vocab_size=$VOCAB_SIZE, lines=$TOK_SAMPLE_LINES) ==="
  SAMPLE_FILE="$WORK/tok_sample_stage1.txt"
  head -n "$TOK_SAMPLE_LINES" "${EXPORT_DIRS[0]}/train.txt" > "$SAMPLE_FILE"
  python generate_training_data/train_tokenizer.py \
    --input_files "$SAMPLE_FILE" \
    --output_path "$TOK" \
    --vocab_size "$VOCAB_SIZE" \
    --input_sentence_size "$TOK_SAMPLE_LINES" \
    --extra_symbols "$SYMBOLS"
fi

echo "=== Checking Stage-1 tokenizer across exports: ${EXPORT_DIRS[*]} ==="
python generate_training_data/check_tokenizer.py \
  --tokenizer_dir "$TOK" \
  --symbols "$SYMBOLS" \
  --exports "${EXPORT_DIRS[@]}" \
  --max_seq_length "$MAX_SEQ_LENGTH"

SCRATCH=$WORK/tmp/$SLURM_JOB_ID                     # node-local /tmp is too small
mkdir -p "$SCRATCH"/{tmp,chunks,data}
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH/tmp DATA_OPTIMIZER_CACHE_FOLDER=$SCRATCH/chunks DATA_OPTIMIZER_DATA_CACHE_FOLDER=$SCRATCH/data

for variant in $PREPARE_VARIANTS; do
  EXP=$WORK/export/$variant
  DATA_OUT=$WORK/tokenized_dataset/stage1_v1/$variant
  echo "=== Building LitData chunks for $variant -> $DATA_OUT (block_size=$BLOCK_SIZE, pad_id=2) ==="
  python generate_training_data/preprocess_data.py \
    --input_path "$EXP" \
    --output_path "$DATA_OUT" \
    --tokenizer_dir "$TOK" \
    --block_size "$BLOCK_SIZE" \
    --pad_to_block \
    --pad_id 2 \
    --num_workers 4
  for s in train valid; do
    [[ -f $DATA_OUT/$s/index.json ]] || { echo "[FATAL] missing $DATA_OUT/$s/index.json" >&2; exit 1; }
  done
done

echo "=== Stage-1 prepare complete ==="
echo "Tokenizer : $TOK (vocab_size=$VOCAB_SIZE)"
echo "Datasets  : $WORK/tokenized_dataset/stage1_v1/{${PREPARE_VARIANTS// /,}}"
echo "Capella GPU reminder: set TOKENS=4.8B explicitly (0.52 epoch on stage1_hybrid; 2.07 epochs on stage1_noprefix)."

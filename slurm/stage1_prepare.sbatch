#!/bin/bash
#SBATCH --job-name=s1-prepare
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Barnard. Stage-1 export -> tokenizer check -> LitData packed chunks.
# Set TOK_ONLY=1 to train $WORK/tokenizer_stage1 once (~15s), or PREPARE_VARIANTS="s1_base ..." (1 per parallel job).
set -euo pipefail
export WORK=${WORK:-/data/horse/ws/luth474h-fmbo/stage1_v1}
export CORPUS=${CORPUS:-$WORK/corpus}
export SWITCHING=${SWITCHING:-$WORK/switching}
source slurm/common.sh cpu

TOK_SAMPLE_LINES=${TOK_SAMPLE_LINES:-500}
PREPARE_VARIANTS=${PREPARE_VARIANTS:-"s1_base"}
SCRATCH_STRIDE=${SCRATCH_STRIDE:-5}
MODE_STRIDE=${MODE_STRIDE:-5}

TOK=$WORK/tokenizer_stage1
SYMBOLS=generate_training_data/tokenizer_symbols_stage1.txt
VOCAB_FILE=generate_training_data/vocab_size_stage1.txt
VOCAB_SIZE=$(cat "$VOCAB_FILE")

# Mode 1: train shared Stage-1 tokenizer once from a fast 500-line sample of shard 0 (zero race condition)
if [[ ${TOK_ONLY:-0} == 1 ]]; then
  if [[ -f $TOK/tokenizer.model ]]; then
    echo "Tokenizer already exists: $TOK/tokenizer.model"
    exit 0
  fi
  echo "=== Training shared Stage-1 tokenizer (vocab_size=$VOCAB_SIZE, lines=$TOK_SAMPLE_LINES) ==="
  SAMPLE_FILE="$WORK/tok_sample_stage1.txt"
  python - "$CORPUS" "$SAMPLE_FILE" "$TOK_SAMPLE_LINES" <<'PY'
import json, sys
from pathlib import Path
from evaluation.prompt import make_history
corpus, out_path, limit = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
lines = []
for f in sorted(corpus.glob("traj_*.jsonl")):
    with open(f) as fh:
        for raw in fh:
            r = json.loads(raw)
            if r.get("split") != "train":
                continue
            lines.append(make_history(r["opt"], r["k"], r["y"], n_init=r["n_init"], dim=r["dim"]).get_prompt())
            if len(lines) >= limit:
                break
    if len(lines) >= limit:
        break
assert lines, f"no train records found in {corpus}"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text("\n".join(lines) + "\n")
print(f"wrote {len(lines)} sample lines -> {out_path}")
PY
  python generate_training_data/train_tokenizer.py \
    --input_files "$SAMPLE_FILE" \
    --output_path "$TOK" \
    --vocab_size "$VOCAB_SIZE" \
    --input_sentence_size "$TOK_SAMPLE_LINES" \
    --extra_symbols "$SYMBOLS"
  exit 0
fi

[[ -f $TOK/tokenizer.model ]] || { echo "[FATAL] missing $TOK/tokenizer.model: run TOK_ONLY=1 first" >&2; exit 1; }

SCRATCH_DIR=$WORK/tmp/$SLURM_JOB_ID
mkdir -p "$SCRATCH_DIR"/{tmp,chunks,data}
trap 'rm -rf "$SCRATCH_DIR"' EXIT
export TMPDIR=$SCRATCH_DIR/tmp DATA_OPTIMIZER_CACHE_FOLDER=$SCRATCH_DIR/chunks DATA_OPTIMIZER_DATA_CACHE_FOLDER=$SCRATCH_DIR/data

for variant in $PREPARE_VARIANTS; do
  EXP=$WORK/export/$variant
  DATA_OUT=$WORK/tokenized_dataset/stage1_v1/$variant
  case "$variant" in
    s1_base|stage1)
      SEQ_LEN=1536
      VAR_ARGS=(--marker --include_init_prefix --n_prefixes 2)
      ;;
    s1_noprefix|stage1_noprefix)
      SEQ_LEN=1536
      VAR_ARGS=(--marker --n_prefixes 0)
      ;;
    s1_mode)
      SEQ_LEN=1536
      VAR_ARGS=(--marker --include_init_prefix --n_prefixes 2 --mode_tokens)
      ;;
    s1_mode_ls)
      SEQ_LEN=2048
      VAR_ARGS=(--marker --include_init_prefix --n_prefixes 2 --mode_tokens --native_scratch --scratch_stride "$SCRATCH_STRIDE")
      ;;
    s1_switch)
      SEQ_LEN=1536
      VAR_ARGS=(--marker --include_init_prefix --n_prefixes 2 --mode_tokens --mode_stride "$MODE_STRIDE" --switching_dir "$SWITCHING")
      ;;
    s1_switch_ls)
      SEQ_LEN=2048
      VAR_ARGS=(--marker --include_init_prefix --n_prefixes 2 --mode_tokens --mode_stride "$MODE_STRIDE" --native_scratch --scratch_stride "$SCRATCH_STRIDE" --switching_dir "$SWITCHING")
      ;;
    *)
      echo "[FATAL] unknown Stage-1 prepare variant: $variant" >&2
      exit 1
      ;;
  esac
  BLK_SIZE=$((SEQ_LEN + 1))

  echo "=== Exporting $variant -> $EXP (max_seq_length=$SEQ_LEN) ==="
  python generate_training_data/compile_traces.py \
    --corpus "$CORPUS" \
    --output_path "$EXP" \
    --max_seq_length "$SEQ_LEN" \
    --workers "$SLURM_CPUS_PER_TASK" \
    "${VAR_ARGS[@]}"

  echo "=== Checking Stage-1 tokenizer on $variant ==="
  python generate_training_data/check_tokenizer.py \
    --tokenizer_dir "$TOK" \
    --symbols "$SYMBOLS" \
    --exports "$EXP" \
    --max_seq_length "$SEQ_LEN"

  echo "=== Building LitData chunks for $variant -> $DATA_OUT (block_size=$BLK_SIZE, pad_id=2) ==="
  python generate_training_data/preprocess_data.py \
    --input_path "$EXP" \
    --output_path "$DATA_OUT" \
    --tokenizer_dir "$TOK" \
    --block_size "$BLK_SIZE" \
    --pack \
    --pad_id 2 \
    --num_workers 4
  for s in train valid; do
    [[ -f $DATA_OUT/$s/index.json ]] || { echo "[FATAL] missing $DATA_OUT/$s/index.json" >&2; exit 1; }
  done
done

echo "=== Stage-1 prepare complete: $PREPARE_VARIANTS ==="

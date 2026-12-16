# The runs: "variant model tokens lr seed" per line. RUNS="..." (same format, separated by ;) selects others.
# log_marker_clean       INIT marker + exact inference-matched prefixes (init + 2 random) + padded block + post-INIT loss mask
# log_marker_clean_inst  same as log_marker_clean, with per-function instance-level BEST labeling
DEFAULT_RUNS="log_marker_clean qwen3_30M 2.4B 1e-3 0
log_marker_clean qwen3_80M 2.4B 5e-4 0"
runs() { tr ';' '\n' <<< "${RUNS:-$DEFAULT_RUNS}" | sed '/^ *$/d'; }
use() {   # use <variant> <model> <tokens> <lr> <seed>: exports the settings and sets RUN, NAME, ...
  case "$1" in
    log_marker_clean)
      export MARKER=1 INCLUDE_INIT_PREFIX=1 N_PREFIXES=2 BEST_MODE=family PAD_TO_BLOCK=1 \
             MAX_SEQ_LENGTH=384 BLOCK_SIZE=385 BSZ=48 PAD_TOKEN_ID=2 MASK_UNTIL_TOKEN=INIT NAME_SUFFIX=_clean ;;
    log_marker_clean_inst)
      export MARKER=1 INCLUDE_INIT_PREFIX=1 N_PREFIXES=2 BEST_MODE=instance PAD_TO_BLOCK=1 \
             MAX_SEQ_LENGTH=384 BLOCK_SIZE=385 BSZ=48 PAD_TOKEN_ID=2 MASK_UNTIL_TOKEN=INIT NAME_SUFFIX=_clean_inst ;;
    *) echo "unknown variant $1" >&2; return 1 ;;
  esac
  [[ $# == 5 ]] || { echo "a run needs: variant model tokens lr seed (got: $*)" >&2; return 1; }
  export MODEL=$2 TOKENS=$3 LR=$4 MODEL_SEED=$5
  source slurm/env.sh
}
label() { echo "$1_${2}_${3}_lr$4"; }

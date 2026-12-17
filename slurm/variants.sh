# The runs: "variant model tokens lr seed" per line. RUNS="..." (same format, separated by ;) selects others.
# BEST is always the winner of the function family.
# log_marker        INIT marker, runs joined back to back in 1025-token blocks (v3 data of November)
# log_marker_clean  INIT marker, 3 prefix lines per run, one padded run per block, loss after INIT (data and checkpoints of December)
# log_marker_pack   the same lines as log_marker_clean, but several whole runs per 1025-token block (no padding to speak of)
# log_marker_last   the data of log_marker_pack; prefix lines have a loss on their last point only
DEFAULT_RUNS="log_marker qwen3_30M 9.6B 1e-3 0
log_marker qwen3_80M 9.6B 5e-4 0"
runs() { tr ';' '\n' <<< "${RUNS:-$DEFAULT_RUNS}" | sed '/^ *$/d'; }
use() {   # use <variant> <model> <tokens> <lr> <seed>: exports the settings and sets RUN, NAME, ...
  export MARKER=1 INCLUDE_INIT_PREFIX=0 N_PREFIXES=0 MAX_SEQ_LENGTH=1024 BSZ=16 PAD_TOKEN_ID="" MASK_UNTIL_TOKEN="" NAME_SUFFIX="" \
         PACK=0 PREFIX_LOSS=all RUN_SUFFIX="" EXPORT_SUFFIX=""
  case "$1" in
    log_marker) ;;
    log_marker_clean)
      export INCLUDE_INIT_PREFIX=1 N_PREFIXES=2 MAX_SEQ_LENGTH=384 BSZ=48 PAD_TOKEN_ID=2 MASK_UNTIL_TOKEN=INIT \
             NAME_SUFFIX=_clean EXPORT_SUFFIX=_clean ;;
    log_marker_pack|log_marker_last)
      export INCLUDE_INIT_PREFIX=1 N_PREFIXES=2 PACK=1 PAD_TOKEN_ID=2 MASK_UNTIL_TOKEN=INIT NAME_SUFFIX=_pack EXPORT_SUFFIX=_clean
      if [[ $1 == log_marker_last ]]; then export PREFIX_LOSS=last RUN_SUFFIX=_last; fi ;;
    *) echo "unknown variant $1" >&2; return 1 ;;
  esac
  export BLOCK_SIZE=$((MAX_SEQ_LENGTH + 1))
  [[ $# == 5 ]] || { echo "a run needs: variant model tokens lr seed (got: $*)" >&2; return 1; }
  export MODEL=$2 TOKENS=$3 LR=$4 MODEL_SEED=$5
  source slurm/env.sh
}
label() { echo "$1_${2}_${3}_lr$4"; }   # run settings without the seed, for compare and match

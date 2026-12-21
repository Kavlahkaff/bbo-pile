# Paths and environments; edit here only. WORK must be reachable from Barnard (CPU) and Capella/Alpha (GPU).
SLURM_ACCOUNT=${SLURM_ACCOUNT:-p_neurasearch}
SLURM_PARTITION=${SLURM_PARTITION:-}
SLURM_QOS=${SLURM_QOS:-}
SBATCH_ARGS=(--account="$SLURM_ACCOUNT")
if [[ -n $SLURM_PARTITION ]]; then SBATCH_ARGS+=(--partition="$SLURM_PARTITION"); fi
if [[ -n $SLURM_QOS ]]; then SBATCH_ARGS+=(--qos="$SLURM_QOS"); fi

CORPUS_VERSION=${CORPUS_VERSION:-v3}   # v3: corpus of November; v4: NM without repeated points, fourier held out;
                                       # v5: v4 with a long search in the GP teacher
WORK=${WORK:-/data/horse/ws/luth474h-fmbo/optimizer_selection_$CORPUS_VERSION}
if [[ $CORPUS_VERSION == v3 ]]; then
  NM_DEDUP=${NM_DEDUP:-0} FAMILIES=${FAMILIES:-"gp rosen sector powers ellipsoid"}
else
  NM_DEDUP=${NM_DEDUP:-1} FAMILIES=${FAMILIES:-"gp rosen sector powers ellipsoid fourier"}
fi
if [[ $CORPUS_VERSION == v5 ]]; then GP_SEARCH=${GP_SEARCH:-long}; else GP_SEARCH=${GP_SEARCH:-short}; fi
CORPUS=${CORPUS:-$WORK/corpus}
MODULES_CPU=${MODULES_CPU:-"release/2026 GCCcore/14.2.0 Python/3.13.1"}
MODULES_GPU=${MODULES_GPU:-"release/25.06 GCCcore/13.3.0 Python/3.12.3 CUDA/13.0.0"}
VENV_CPU=${VENV_CPU:-/data/horse/ws/luth474h-fmbo/bbo-pile/.venv-datagen}
VENV_GPU=${VENV_GPU:-/data/horse/ws/luth474h-fmbo/bbo-pile/.venv-litgpt}
WANDB_ENV_FILE=${WANDB_ENV_FILE:-${REPO:-$PWD}/.env.wandb}
TRAIN_FUNCS=${TRAIN_FUNCS:-99996}
GP_WARPED=${GP_WARPED:-0}

# experiment; set by slurm/variants.sh. Empty values are meaningful, so nothing here may replace an empty value by a default.
MARKER=${MARKER-1}                     # 1: INIT marker at the end of the initial design
INCLUDE_INIT_PREFIX=${INCLUDE_INIT_PREFIX-0}
N_PREFIXES=${N_PREFIXES-0}
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-1024}
BLOCK_SIZE=${BLOCK_SIZE:-$((MAX_SEQ_LENGTH + 1))}
BSZ=${BSZ:-16}
PAD_TOKEN_ID=${PAD_TOKEN_ID-}          # empty: no padding in the data
MASK_UNTIL_TOKEN=${MASK_UNTIL_TOKEN-}  # empty: loss on every token
PACK=${PACK:-0}                        # 1: several whole runs per block
PREFIX_LOSS=${PREFIX_LOSS:-all}        # last: prefix lines have a loss on their last point only (packed data)
NAME_SUFFIX=${NAME_SUFFIX-}            # of the tokenized data
EXPORT_SUFFIX=${EXPORT_SUFFIX-}        # of the text lines, which several data sets can share
RUN_SUFFIX=${RUN_SUFFIX-}              # of the model, when only the training differs
SHUFFLE_PREFIXES=${SHUFFLE_PREFIXES:-0} # GP imitation (datagen/augment_gp.py, compile_traces.py): shuffled prefix lines per GP run
K_SAMPLES=${K_SAMPLES:-0}              # draws of the teacher at the last step of GP prefix lines (0: one)
SCRATCH=${SCRATCH:-0}                  # 1: the teacher's length scales before every GP proposal (GP tag)
SCRATCH_ON_BEST=${SCRATCH_ON_BEST:-0}  # 1: also emit mode tokens + length scales on GP-won BEST (v4 log_marker_ls_best)
DART=${DART:-0}                        # 1: add the GP runs with injected mistakes
GP_EXTRAS=${GP_EXTRAS:-$WORK/gp_extras}
MODEL=${MODEL:-qwen3_30M}
TOKENS=${TOKENS:-2.4B}
LR=${LR:-1e-3}
MODEL_SEED=${MODEL_SEED:-0}
SPLIT=${SPLIT:-test}                   # test | val
TEMP=${TEMP:-1}
TEMP_FIRST=${TEMP_FIRST:-}
TEMP_SWITCH=${TEMP_SWITCH:-0}
TAGS=${TAGS:-"GP NM RS BEST"}

NAME=ALL_BEST_log_noUNK_marker${NAME_SUFFIX}
TOK=$WORK/tokenizer_marker
SYMBOLS=generate_training_data/tokenizer_symbols_marker.txt
VOCAB_FILE=generate_training_data/vocab_size_marker.txt
MARKER_ARG=(); [[ $MARKER == 1 ]] && MARKER_ARG=(--marker)
COMPILE_ARGS=("${MARKER_ARG[@]}" --max_seq_length "$MAX_SEQ_LENGTH")
if [[ $INCLUDE_INIT_PREFIX == 1 ]]; then COMPILE_ARGS+=(--include_init_prefix); fi
if [[ $N_PREFIXES != 0 ]]; then COMPILE_ARGS+=(--n_prefixes "$N_PREFIXES"); fi
if [[ $SHUFFLE_PREFIXES != 0 ]]; then COMPILE_ARGS+=(--shuffle_prefixes "$SHUFFLE_PREFIXES"); fi
if [[ $K_SAMPLES != 0 ]]; then COMPILE_ARGS+=(--k_samples "$K_SAMPLES"); fi
if [[ $SCRATCH == 1 ]]; then COMPILE_ARGS+=(--scratch); fi
if [[ $SCRATCH_ON_BEST == 1 ]]; then COMPILE_ARGS+=(--scratch_on_best); fi
if [[ $DART == 1 ]]; then COMPILE_ARGS+=(--dart); fi
if [[ $K_SAMPLES != 0 || $SCRATCH == 1 || $SCRATCH_ON_BEST == 1 || $DART == 1 ]]; then COMPILE_ARGS+=(--gp_extras "$GP_EXTRAS"); fi
STUDENT_ARGS=()
if [[ $SCRATCH_ON_BEST == 1 ]]; then
  STUDENT_ARGS=(--scratch --scratch_on_best --mode_temp "${MODE_TEMP:-0.0}")
elif [[ $SCRATCH == 1 ]]; then
  STUDENT_ARGS=(--scratch)
fi
PREPROCESS_ARGS=(--block_size "$BLOCK_SIZE")
if [[ $PACK == 1 ]]; then PREPROCESS_ARGS+=(--pack); elif [[ -n $PAD_TOKEN_ID ]]; then PREPROCESS_ARGS+=(--pad_to_block); fi
TRAIN_EXTRA_ARGS=()
if [[ -n $PAD_TOKEN_ID ]]; then TRAIN_EXTRA_ARGS+=(--pad_token_id "$PAD_TOKEN_ID"); fi
if [[ -n $MASK_UNTIL_TOKEN ]]; then TRAIN_EXTRA_ARGS+=(--mask_until_token "$MASK_UNTIL_TOKEN"); fi
if [[ $PACK == 1 ]]; then TRAIN_EXTRA_ARGS+=(--packed --prefix_loss "$PREFIX_LOSS"); fi
NM_DEDUP_ARG=(); [[ $NM_DEDUP == 1 ]] && NM_DEDUP_ARG=(--nm_dedup)
GP_WARPED_ARG=(); [[ $GP_WARPED == 1 ]] && GP_WARPED_ARG=(--gp_warped)
TEMP_SCHED_ARGS=()
if [[ $TEMP_SWITCH != 0 && -n $TEMP_FIRST ]]; then
  TEMP_SCHED_ARGS=(--temp_first "$TEMP_FIRST" --temp_switch "$TEMP_SWITCH")
fi

DATA=$WORK/tokenized_dataset/selection_v1/$NAME
EXPORT=$WORK/export/ALL_BEST_log_noUNK_marker$EXPORT_SUFFIX
RUN=${NAME}${RUN_SUFFIX}_${MODEL}_${TOKENS}
if [[ $LR != 5e-3 ]]; then RUN+=_lr$LR; fi
if [[ $MODEL_SEED != 0 ]]; then RUN+=_s$MODEL_SEED; fi
CKPT=$WORK/checkpoints/selection_v1/$RUN
SUFFIX=""
if [[ $SPLIT != test ]]; then SUFFIX+="_$SPLIT"; fi
if [[ $TEMP_SWITCH != 0 && -n $TEMP_FIRST ]]; then
  SUFFIX+="_Tf${TEMP_FIRST}s${TEMP_SWITCH}_T${TEMP}"
elif [[ $TEMP != 1 ]]; then
  SUFFIX+="_T${TEMP}"
fi
ROLLOUTS=$WORK/rollouts$SUFFIX REPORTS=$WORK/reports$SUFFIX

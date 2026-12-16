# Paths and environments; edit here only. WORK must be reachable from Barnard (CPU) and Capella/Alpha (GPU).
SLURM_ACCOUNT=${SLURM_ACCOUNT:-p_neurasearch}
SLURM_PARTITION=${SLURM_PARTITION:-}
SLURM_QOS=${SLURM_QOS:-}
SBATCH_ARGS=(--account="$SLURM_ACCOUNT")
if [[ -n $SLURM_PARTITION ]]; then SBATCH_ARGS+=(--partition="$SLURM_PARTITION"); fi
if [[ -n $SLURM_QOS ]]; then SBATCH_ARGS+=(--qos="$SLURM_QOS"); fi

WORK=${WORK:-/data/horse/ws/luth474h-fmbo/optimizer_selection_v4}
CORPUS=${CORPUS:-$WORK/corpus}
NM_DEDUP=${NM_DEDUP:-1}
FAMILIES=${FAMILIES:-"gp rosen sector powers ellipsoid fourier"}
MODULES_CPU=${MODULES_CPU:-"release/2026 GCCcore/14.2.0 Python/3.13.1"}
MODULES_GPU=${MODULES_GPU:-"release/25.06 GCCcore/13.3.0 Python/3.12.3 CUDA/13.0.0"}
VENV_CPU=${VENV_CPU:-/data/horse/ws/luth474h-fmbo/bbo-pile/.venv-datagen}
VENV_GPU=${VENV_GPU:-/data/horse/ws/luth474h-fmbo/bbo-pile/.venv-litgpt}
WANDB_ENV_FILE=${WANDB_ENV_FILE:-${REPO:-$PWD}/.env.wandb}
TRAIN_FUNCS=${TRAIN_FUNCS:-99996}
GP_WARPED=${GP_WARPED:-0}

# experiment; normally set by slurm/variants.sh
MARKER=${MARKER:-1}                    # 1: INIT marker at the end of the initial design
INCLUDE_INIT_PREFIX=${INCLUDE_INIT_PREFIX:-1}
N_PREFIXES=${N_PREFIXES:-2}
BEST_MODE=${BEST_MODE:-family}         # family | instance
PAD_TO_BLOCK=${PAD_TO_BLOCK:-1}        # 1: right-pad each sequence to BLOCK_SIZE (no cross-trajectory bleed)
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-384}
BLOCK_SIZE=${BLOCK_SIZE:-$((MAX_SEQ_LENGTH + 1))}
BSZ=${BSZ:-48}
PAD_TOKEN_ID=${PAD_TOKEN_ID:-2}
MASK_UNTIL_TOKEN=${MASK_UNTIL_TOKEN:-INIT}
NAME_SUFFIX=${NAME_SUFFIX:-_clean}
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
COMPILE_ARGS=("${MARKER_ARG[@]}" --best_mode "$BEST_MODE")
if [[ $INCLUDE_INIT_PREFIX == 1 ]]; then COMPILE_ARGS+=(--include_init_prefix); fi
if [[ $N_PREFIXES != 0 ]]; then COMPILE_ARGS+=(--n_prefixes "$N_PREFIXES"); fi
PREPROCESS_ARGS=(--block_size "$BLOCK_SIZE")
if [[ $PAD_TO_BLOCK == 1 ]]; then PREPROCESS_ARGS+=(--pad_to_block); fi
TRAIN_EXTRA_ARGS=()
if [[ -n $PAD_TOKEN_ID ]]; then TRAIN_EXTRA_ARGS+=(--pad_token_id "$PAD_TOKEN_ID"); fi
if [[ -n $MASK_UNTIL_TOKEN ]]; then TRAIN_EXTRA_ARGS+=(--mask_until_token "$MASK_UNTIL_TOKEN"); fi
NM_DEDUP_ARG=(); [[ $NM_DEDUP == 1 ]] && NM_DEDUP_ARG=(--nm_dedup)
GP_WARPED_ARG=(); [[ $GP_WARPED == 1 ]] && GP_WARPED_ARG=(--gp_warped)
TEMP_SCHED_ARGS=()
if [[ $TEMP_SWITCH != 0 && -n $TEMP_FIRST ]]; then
  TEMP_SCHED_ARGS=(--temp_first "$TEMP_FIRST" --temp_switch "$TEMP_SWITCH")
fi

DATA=$WORK/tokenized_dataset/selection_v1/$NAME
RUN=${NAME}_${MODEL}_${TOKENS}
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

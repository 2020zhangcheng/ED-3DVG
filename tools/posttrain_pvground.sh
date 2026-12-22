#!/usr/bin/env bash
# Stage 2: Post-training PVGround with symmetry-equivariant dual-view
# augmentation and minimal dual-consensus EMA distillation.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=2,3 bash tools/posttrain_pvground.sh
#   DATASET=nr3d CUDA_VISIBLE_DEVICES=2,3 bash tools/posttrain_pvground.sh
#   touch logs/STOP_TRAINING

set -u
cd "$(dirname "$0")/.." || exit 1

DATASET=${DATASET:-scanrefer}
case "$DATASET" in
    scanrefer) DEFAULT_INIT_CKPT=./data/PV-Ground_ScanRefer_single.pth ;;
    nr3d) DEFAULT_INIT_CKPT=./data/PV-Ground_NR3D_single.pth ;;
    *) echo "Unsupported DATASET=$DATASET (use scanrefer or nr3d)" >&2; exit 1 ;;
esac

EXP=${EXP:-PVGround_${DATASET}_posttrain_dualcons}
EXP_ROOT=./logs/$DATASET/$EXP
WRAPPER_LOG=./logs/posttrain_pvground_${DATASET}_restart.log
STOP_FILE=./logs/STOP_TRAINING

INIT_CKPT=${INIT_CKPT-$DEFAULT_INIT_CKPT}

SAVE_FREQ=${SAVE_FREQ:-1}
VAL_FREQ=${VAL_FREQ:-1}
PRINT_FREQ=${PRINT_FREQ:-100}
BATCH_SIZE=${BATCH_SIZE:-8}
ACCUM_STEPS=${ACCUM_STEPS:-1}
MAX_EPOCH=${MAX_EPOCH:-6}
LR=${LR:-1e-5}
LR_BACKBONE=${LR_BACKBONE:-2e-5}
LR_TEXT=${LR_TEXT:-1e-6}
LR_DECAY_EPOCHS=${LR_DECAY_EPOCHS:-"3 5"}
LR_DECAY_RATE=${LR_DECAY_RATE:-0.1}

MIRROR_PROB=${MIRROR_PROB:-1.0}
VIEW_SYN_PROB=${VIEW_SYN_PROB:-1.0}
REL_SYNONYM_PROB=${REL_SYNONYM_PROB:-0}
BUCKET_B_D4_REFLECT=${BUCKET_B_D4_REFLECT:-0}
BUCKET_C_EXACT_D4=${BUCKET_C_EXACT_D4:-0}
BUCKET_C_ROT_JITTER=${BUCKET_C_ROT_JITTER:-0}
SCALE_JITTER=${SCALE_JITTER:-0.02}
COLOR_AUG_V2=${COLOR_AUG_V2:-0}

CONSISTENCY_WEIGHT=${CONSISTENCY_WEIGHT:-1.0}
W_BOX_CONS=${W_BOX_CONS:-1.0}
W_ID_SEM=${W_ID_SEM:-1.0}
CAND_SCORE_TEMP=${CAND_SCORE_TEMP:-0.2}
POS_THR=${POS_THR:-0.5}
NEG_THR=${NEG_THR:-0.25}
CONS_WARMUP_FRAC=${CONS_WARMUP_FRAC:-0.15}
CONS_SCHEDULE=${CONS_SCHEDULE:-cosine}
EMA_DECAY=${EMA_DECAY:-0.998}
EMA_GATE_IOU=${EMA_GATE_IOU:-0.5}

MAX_RESTARTS=${MAX_RESTARTS:-20}
RESTART_DELAY=${RESTART_DELAY:-30}
BASE_PORT=${MASTER_PORT:-4466}
FAST_FAIL_LIMIT=3
FAST_FAIL_SECONDS=180

read -r -a DECAY_EPOCHS <<<"$LR_DECAY_EPOCHS"

if ! python -c 'import torch' >/dev/null 2>&1; then
    echo "python cannot import torch - activate the env first (conda activate 3dgrounding)" >&2
    exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-600}
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-1048576}
export TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}
export TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG:-INFO}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,3}
export CUDA_VISIBLE_DEVICES
NPROC=${NPROC:-$(awk -F',' '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")}

log() {
    local msg
    msg=$(printf '[%s] %s' "$(date '+%m/%d %H:%M:%S')" "$*")
    printf '%s\n' "$msg"
    printf '%s\n' "$msg" >>"$WRAPPER_LOG"
}

latest_ckpt() {
    find "$EXP_ROOT" -maxdepth 2 -type f -name 'ckpt_epoch_*.pth' \
        ! -name 'ckpt_epoch_last.pth' -printf '%T@ %p\n' 2>/dev/null \
        | sort -n | tail -n 1 | cut -d' ' -f2-
}

mkdir -p ./logs
log "stage=posttrain model=PVGround dataset=$DATASET devices=$CUDA_VISIBLE_DEVICES nproc=$NPROC batch/GPU=$BATCH_SIZE accum=$ACCUM_STEPS max_epoch=$MAX_EPOCH"
log "exp=$EXP init_ckpt=${INIT_CKPT:-<none>} lr=$LR/$LR_BACKBONE/$LR_TEXT decay@[$LR_DECAY_EPOCHS] cons=(lam=$CONSISTENCY_WEIGHT sched=$CONS_SCHEDULE box=$W_BOX_CONS sem=$W_ID_SEM)"

aug_args=(--scale_jitter "$SCALE_JITTER")
[ "$BUCKET_B_D4_REFLECT" = "1" ] && aug_args+=(--bucket_b_d4_reflect)
[ "$BUCKET_C_EXACT_D4" = "1" ] && aug_args+=(--bucket_c_exact_d4)
[ "$BUCKET_C_ROT_JITTER" != "0" ] && aug_args+=(--bucket_c_rot_jitter "$BUCKET_C_ROT_JITTER")
[ "$COLOR_AUG_V2" = "1" ] && aug_args+=(--color_aug_v2)

dual_args=(
    --dual_view --consistency_weight "$CONSISTENCY_WEIGHT"
    --pos_thr "$POS_THR" --neg_thr "$NEG_THR"
    --cons_warmup_frac "$CONS_WARMUP_FRAC"
    --cons_schedule "$CONS_SCHEDULE"
    --ema_decay "$EMA_DECAY" --ema_gate_iou "$EMA_GATE_IOU"
    --w_box_cons "$W_BOX_CONS" --w_id_sem "$W_ID_SEM"
    --cand_score_temp "$CAND_SCORE_TEMP"
)

stop=0
trap 'stop=1' INT TERM

restarts=0
fast_fails=0
while :; do
    if [ "$stop" -eq 1 ]; then
        log "signal received, stopping"
        break
    fi
    if [ -e "$STOP_FILE" ]; then
        log "$STOP_FILE found, stopping (remove it before the next launch)"
        break
    fi

    resume_args=()
    ckpt=$(latest_ckpt)
    if [ -n "$ckpt" ]; then
        log "resuming from $ckpt (weights, optimiser, scheduler and epoch)"
        resume_args=(--resume --checkpoint_path "$ckpt")
    elif [ -n "${INIT_CKPT:-}" ] && [ -f "$INIT_CKPT" ]; then
        log "initialising from $INIT_CKPT (weights only, fresh optimiser, epoch 1)"
        resume_args=(--checkpoint_path "$INIT_CKPT")
    else
        log "warning: INIT_CKPT not found (${INIT_CKPT:-<none>}), training from scratch"
    fi
    port=$((BASE_PORT + restarts))

    started=$SECONDS
    python -m torch.distributed.launch \
        --nproc_per_node "$NPROC" --master_port "$port" \
        train_dist_mod.py --num_decoder_layers 6 --num_target 256 \
        --use_color \
        --weight_decay 0.0005 --clip_norm 0.1 \
        --data_root ./data/ \
        --val_freq "$VAL_FREQ" --batch_size "$BATCH_SIZE" --save_freq "$SAVE_FREQ" \
        --print_freq "$PRINT_FREQ" --accum_steps "$ACCUM_STEPS" \
        --lr_backbone="$LR_BACKBONE" --lr="$LR" --text_encoder_lr="$LR_TEXT" \
        --dataset "$DATASET" --test_dataset "$DATASET" \
        --joint_det --use_soft_token_loss --use_contrastive_align \
        --lr_decay_epochs "${DECAY_EPOCHS[@]}" --lr_decay_rate "$LR_DECAY_RATE" \
        --mirror_chirality_prob "$MIRROR_PROB" \
        --view_synonym_prob "$VIEW_SYN_PROB" \
        --rel_synonym_prob "$REL_SYNONYM_PROB" \
        "${aug_args[@]+"${aug_args[@]}"}" \
        "${dual_args[@]}" \
        --self_attend \
        --log_dir ./logs/ \
        --max_epoch "$MAX_EPOCH" \
        --model PVGround \
        --exp "$EXP" \
        "${resume_args[@]+"${resume_args[@]}"}" \
        ${EXTRA_ARGS:-}
    rc=$?
    ran=$((SECONDS - started))

    if [ "$rc" -eq 0 ]; then
        log "post-training finished normally after ${ran}s"
        break
    fi
    if [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then
        log "trainer interrupted by a signal (rc=$rc), not restarting"
        break
    fi

    if [ "$ran" -lt "$FAST_FAIL_SECONDS" ]; then
        fast_fails=$((fast_fails + 1))
        log "trainer exited rc=$rc after ${ran}s - fast failure $fast_fails/$FAST_FAIL_LIMIT"
    else
        fast_fails=0
        log "trainer exited rc=$rc after ${ran}s"
    fi
    if [ "$fast_fails" -ge "$FAST_FAIL_LIMIT" ]; then
        log "giving up: $FAST_FAIL_LIMIT crashes within ${FAST_FAIL_SECONDS}s, check the log above"
        exit "$rc"
    fi

    restarts=$((restarts + 1))
    if [ "$restarts" -gt "$MAX_RESTARTS" ]; then
        log "giving up after $MAX_RESTARTS restarts"
        exit "$rc"
    fi
    log "restarting in ${RESTART_DELAY}s (restart $restarts/$MAX_RESTARTS)"
    sleep "$RESTART_DELAY"
done

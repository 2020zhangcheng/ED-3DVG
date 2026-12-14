#!/usr/bin/env bash
# Evaluate single-stage MCLN on ScanRefer or NR3D.
#
# Usage:
#   CKPT=./logs/scanrefer/<exp>/<ts>/ckpt_epoch_last.pth bash tools/test_mcln.sh
#   DATASET=nr3d CKPT=./logs/nr3d/<exp>/<ts>/ckpt_epoch_last.pth bash tools/test_mcln.sh

set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

DATASET=${DATASET:-scanrefer}
case "$DATASET" in
    scanrefer) DEFAULT_CKPT=./data/MCLN_ScanRefer_single.pth ;;
    nr3d) DEFAULT_CKPT=./data/MCLN_NR3D_single.pth ;;
    *) echo "Unsupported DATASET=$DATASET (use scanrefer or nr3d)" >&2; exit 1 ;;
esac

CKPT=${CKPT:-$DEFAULT_CKPT}

TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3} \
python -m torch.distributed.launch \
    --nproc_per_node ${NPROC:-1} --master_port ${MASTER_PORT:-1112} \
    train_dist_mod.py --num_decoder_layers 6 --num_target 256 \
    --use_color \
    --data_root ./data/ \
    --batch_size ${BATCH_SIZE:-16} --print_freq 500 \
    --dataset "$DATASET" --test_dataset "$DATASET" \
    --joint_det \
    --use_soft_token_loss --use_contrastive_align \
    --log_dir ./logs/ \
    --self_attend \
    --model MCLN \
    --eval \
    --checkpoint_path "$CKPT" \
    ${EXTRA_ARGS:-}

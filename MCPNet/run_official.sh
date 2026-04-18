#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <index> [aux_weight]"
  echo "Example: $0 CUB_official 1.0"
  exit 1
fi

INDEX="$1"
AUX_WEIGHT="${2:-0}"

python train.py --index "${INDEX}" \
  --optimizer adam --lr 0.0001 --epoch 100 --devices 0 \
  --model ResNet --basic_model resnet50_relu \
  --dataset_name CUB --dataloader load_data_train_val_classify \
  --concept_cha 32 32 32 32 --concept_per_layer 8 16 32 64 \
  --margin 0.01 \
  --train_batch_size 32 --val_batch_size 32 \
  --train_dataset_path ./data/CUB_200_2011/train \
  --val_dataset_path ./data/CUB_200_2011/test \
  --DIV_warmup_epochs 3 6 --DIV_warmup_weights 0 0 0 \
  --aux_weight "${AUX_WEIGHT}"

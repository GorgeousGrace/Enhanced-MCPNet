#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <base_index> [extra_args...]"
  echo "Example: $0 1 --optimizer adam --lr 0.0001 --epoch 100 --devices 0 --model ResNet --basic_model resnet50_relu --dataset_name CUB --dataloader load_data_train_val_classify --train_batch_size 32 --val_batch_size 32 --concept_per_layer 8 16 32 64 --train_dataset_path ./data/CUB_200_2011/train --val_dataset_path ./data/CUB_200_2011/test"
  exit 1
fi

BASE_INDEX="$1"
shift || true

COMMON_ARGS=("$@")

# Baseline
python train.py --index "${BASE_INDEX}_base" --DIV_weight 0 "${COMMON_ARGS[@]}"

# Diversity
python train.py --index "${BASE_INDEX}_div" --DIV_weight 10.0 "${COMMON_ARGS[@]}"

#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <base_index> [extra_args...]"
  echo "Example: $0 1 --optimizer adam --lr 0.0001 --epoch 10 --devices 0 --model ResNet --basic_model resnet50_relu --dataset_name CUB --dataloader load_data_train_val_classify --train_batch_size 32 --val_batch_size 32 --concept_per_layer 8 16 32 64 --train_dataset_path ./data/CUB_200_2011/train --val_dataset_path ./data/CUB_200_2011/test"
  exit 1
fi

BASE_INDEX="$1"
shift || true
COMMON_ARGS=("$@")

for RUN in 1 2 3; do
  python train.py --index "${BASE_INDEX}_base_r${RUN}" --DIV_warmup_epochs 3 6 --DIV_warmup_weights 0 0 0 "${COMMON_ARGS[@]}"
  python train.py --index "${BASE_INDEX}_div_r${RUN}" --DIV_warmup_epochs 3 6 --DIV_warmup_weights 0 0.2 0.5 "${COMMON_ARGS[@]}"
done

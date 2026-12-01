#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Ablation 2: Pure MALA linear attention across all 4 stages (l,l,l,l) vs default hybrid (l,l,v,v)
EPOCHS=${EPOCHS:-50}
BATCH_SIZE=${BATCH_SIZE:-64}
INPUT_SIZE=${INPUT_SIZE:-128}
DATA_PATH=${DATA_PATH:-./data}

.venv/bin/torchrun --nproc_per_node=1 main.py \
  --model MALA_T \
  --data-set CIFAR \
  --data-path "$DATA_PATH" \
  --input-size "$INPUT_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --num_workers 4 \
  --epochs "$EPOCHS" \
  --warmup-epochs 5 \
  --lr 4e-3 \
  --drop-path 0.05 \
  --no-repeated-aug \
  --attn-mode mala \
  --stage-attn l,l,l,l \
  --output_dir ./outputs/03_all_mala_linear

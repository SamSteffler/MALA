#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Ablation 1: Replace MALA's magnitude-aware attention with standard normalized linear attention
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
  --attn-mode std_linear \
  --stage-attn l,l,v,v \
  --output_dir ./outputs/02_std_linear_no_mag

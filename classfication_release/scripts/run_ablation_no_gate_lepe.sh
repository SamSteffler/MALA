#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Ablation 4: Remove 5x5 LePE local enhancement conv and multiplicative output gate o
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
  --stage-attn l,l,v,v \
  --no-lepe \
  --no-attn-gate \
  --output_dir ./outputs/05_no_lepe_no_gate

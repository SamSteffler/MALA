#!/usr/bin/env bash
# Master runner: launches all CIFAR-100 ablation experiments sequentially.
# Edit EPOCHS, BATCH_SIZE, INPUT_SIZE, DATA_PATH to suit your setup.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=".venv/bin/python"
EPOCHS=${EPOCHS:-30}
BATCH_SIZE=${BATCH_SIZE:-64}
INPUT_SIZE=${INPUT_SIZE:-128}
DATA_PATH=${DATA_PATH:-./data}
SEED=${SEED:-42}
LR=${LR:-4e-3}

# Single-GPU: call python directly (no torchrun) so no TCP rendezvous is needed.
# init_distributed_mode() will detect no RANK/WORLD_SIZE and run non-distributed.
COMMON=(
  --model MALA_T
  --data-set CIFAR
  --data-path "$DATA_PATH"
  --input-size "$INPUT_SIZE"
  --batch-size "$BATCH_SIZE"
  --num_workers 4
  --epochs "$EPOCHS"
  --warmup-epochs 5
  --lr "$LR"
  --weight-decay 0.05
  --drop-path 0.05
  --smoothing 0.1
  --no-repeated-aug
  --no-model-ema
  --seed "$SEED"
  --device cuda
)

run_exp() {
  local name="$1"; shift
  local outdir="./outputs/$name"
  echo ""
  echo "============================================================"
  echo "  STARTING: $name"
  echo "  Output  : $outdir"
  echo "  Time    : $(date)"
  echo "============================================================"
  mkdir -p "$outdir"
  if [ -f "$outdir/summary.json" ]; then
    echo "  [SKIP] Already completed. Delete $outdir/summary.json to re-run."
    return
  fi
  "$PYTHON" main.py \
    "${COMMON[@]}" \
    --output_dir "$outdir" \
    "$@" 2>&1 | tee "$outdir/train.log"
  echo "  DONE: $name at $(date)"
}

# 01: Baseline (MALA, hybrid stages l,l,v,v)
run_exp "01_baseline_mala_t" \
  --attn-mode mala \
  --stage-attn l,l,v,v

# 02: Standard Linear Attention (no magnitude correction)
run_exp "02_std_linear_no_mag" \
  --attn-mode std_linear \
  --stage-attn l,l,v,v

# 03: All-MALA stages (pure linear across all 4 stages)
run_exp "03_all_mala_linear" \
  --attn-mode mala \
  --stage-attn l,l,l,l

# 04: All Vanilla Softmax stages
run_exp "04_all_softmax" \
  --stage-attn v,v,v,v

# 05: No LePE + No gate (ablate local-enhancement components)
run_exp "05_no_lepe_no_gate" \
  --attn-mode mala \
  --stage-attn l,l,v,v \
  --no-lepe \
  --no-attn-gate

# 06: BatchNorm instead of LayerNorm
run_exp "06_norm_batchnorm" \
  --attn-mode mala \
  --stage-attn l,l,v,v \
  --norm-type bn

# 07: No FFN depthwise residual conv
run_exp "07_no_ffn_subconv" \
  --attn-mode mala \
  --stage-attn l,l,v,v \
  --no-ffn-subconv

echo ""
echo "============================================================"
echo "  ALL EXPERIMENTS COMPLETE at $(date)"
echo "============================================================"

# Collect all summaries
echo ""
echo "── Results Summary ──────────────────────────────────────────"
printf "%-32s  %8s  %8s  %8s  %8s\n" "Experiment" "Top-1%" "Params" "FLOPs-G" "VRAM-MB"
for d in outputs/0*/; do
  if [ -f "$d/summary.json" ]; then
    name=$(basename "$d")
    acc=$("$PYTHON" -c "import json; d=json.load(open('$d/summary.json')); print(f\"{d['max_accuracy']:.2f}\")")
    params=$("$PYTHON" -c "import json; d=json.load(open('$d/summary.json')); print(f\"{d['n_parameters']/1e6:.1f}M\")")
    flops=$("$PYTHON" -c "import json; d=json.load(open('$d/summary.json')); print(f\"{d.get('total_flops',0)/1e9:.2f}\")")
    vram=$("$PYTHON" -c "import json; d=json.load(open('$d/summary.json')); print(f\"{d.get('peak_vram_mb',0):.0f}\")")
    printf "%-32s  %8s  %8s  %8s  %8s\n" "$name" "$acc" "$params" "$flops" "$vram"
  fi
done

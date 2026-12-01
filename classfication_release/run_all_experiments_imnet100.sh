#!/usr/bin/env bash
# Master runner (ImageNet-100): launches the ablation experiments sequentially.
# Env overrides: EPOCHS BATCH_SIZE INPUT_SIZE DATA_PATH SEEDS VARIANTS LR NUM_WORKERS PYTHON
#   e.g. SEEDS="42 43 44" VARIANTS="01 02 06" ./run_all_experiments_imnet100.sh
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-.venv/bin/python}
EPOCHS=${EPOCHS:-30}
BATCH_SIZE=${BATCH_SIZE:-64}
INPUT_SIZE=${INPUT_SIZE:-128}
DATA_PATH=${DATA_PATH:-./data/imagenet100}   # must contain train/<class>/ and val/<class>/
SEEDS=${SEEDS:-"42"}
VARIANTS=${VARIANTS:-"01 02 03 04 05 06 07"}
LR=${LR:-4e-3}
NUM_WORKERS=${NUM_WORKERS:-4}
TAG=${TAG:-imnet100}

# ---- sanity check of the dataset ------------------------------------------
for s in train val; do
  [ -d "$DATA_PATH/$s" ] || { echo "ERROR: $DATA_PATH/$s not found (run prepare_imagenet100.py)"; exit 1; }
done
NCLS=$(find -L "$DATA_PATH/train" -mindepth 1 -maxdepth 1 -type d | wc -l)
NVALCLS=$(find -L "$DATA_PATH/val" -mindepth 1 -maxdepth 1 -type d | wc -l)
NTR=$(find -L "$DATA_PATH/train" -type f | wc -l)
NVA=$(find -L "$DATA_PATH/val" -type f | wc -l)
echo "Dataset: $DATA_PATH | classes=$NCLS train=$NTR val=$NVA"
if [ "$NCLS" -ne 100 ] || [ "$NVALCLS" -ne 100 ]; then
  echo "ERROR: expected 100 train and validation class directories, found $NCLS and $NVALCLS"
  exit 1
fi
if [ "$NTR" -eq 0 ] || [ "$NVA" -eq 0 ]; then
  echo "ERROR: train and validation splits must both contain files"
  exit 1
fi
if ! diff -q \
  <(find -L "$DATA_PATH/train" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort) \
  <(find -L "$DATA_PATH/val" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort) >/dev/null; then
  echo "ERROR: train and validation class directories do not match"
  exit 1
fi

# Single-GPU: call python directly (no torchrun). --data-set IMNET reads ImageFolder
# train/ and val/; requires datasets.py to infer nb_classes from the folder (see patch).
COMMON=(
  --model MALA_T
  --data-set IMNET
  --data-path "$DATA_PATH"
  --input-size "$INPUT_SIZE"
  --batch-size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --epochs "$EPOCHS"
  --warmup-epochs 5
  --lr "$LR"
  --weight-decay 0.05
  --drop-path 0.05
  --smoothing 0.1
  --no-repeated-aug
  --no-model-ema
  --device cuda
)

want() { [[ " $VARIANTS " == *" $1 "* ]]; }

run_exp() {
  local id="$1" name="$2" seed="$3"; shift 3
  want "$id" || return 0
  local outdir="./outputs/$TAG/${id}_${name}_s${seed}"
  echo ""
  echo "============================================================"
  echo "  STARTING: ${id}_${name}  seed=$seed"
  echo "  Output  : $outdir"
  echo "  Time    : $(date)"
  echo "============================================================"
  mkdir -p "$outdir"
  if [ -f "$outdir/summary.json" ]; then
    echo "  [SKIP] Already completed. Delete $outdir/summary.json to re-run."
    return 0
  fi
  "$PYTHON" main.py "${COMMON[@]}" --seed "$seed" --output_dir "$outdir" "$@" 2>&1 | tee "$outdir/train.log"
  echo "  DONE: ${id}_${name} at $(date)"
}

# Seeds in the outer loop: a full pass over all variants finishes before the next seed starts.
for SEED in $SEEDS; do
  run_exp 01 baseline_mala_t   "$SEED" --attn-mode mala       --stage-attn l,l,v,v
  run_exp 02 std_linear_no_mag "$SEED" --attn-mode std_linear --stage-attn l,l,v,v
  run_exp 03 all_mala_linear   "$SEED" --attn-mode mala       --stage-attn l,l,l,l
  run_exp 04 all_softmax       "$SEED"                        --stage-attn v,v,v,v
  run_exp 05 no_lepe_no_gate   "$SEED" --attn-mode mala       --stage-attn l,l,v,v --no-lepe --no-attn-gate
  run_exp 06 norm_batchnorm    "$SEED" --attn-mode mala       --stage-attn l,l,v,v --norm-type bn
  run_exp 07 no_ffn_subconv    "$SEED" --attn-mode mala       --stage-attn l,l,v,v --no-ffn-subconv
done

echo ""
echo "============================================================"
echo "  ALL EXPERIMENTS COMPLETE at $(date)"
echo "============================================================"

# ---- summary (mean ± std over seeds) ---------------------------------------
"$PYTHON" - "$TAG" << 'PY'
import sys, json, glob, os, re, statistics as st
from collections import defaultdict
g = defaultdict(list)
for f in sorted(glob.glob(f"outputs/{sys.argv[1]}/*/summary.json")):
    g[re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(f)))].append(json.load(open(f)))
ms = lambda v: f"{st.mean(v):.2f}" + (f"±{st.stdev(v):.2f}" if len(v) > 1 else "")
print(f"{'Experiment':<28}{'n':>2} {'Top-1 %':>13} {'Params':>8} {'FLOPs-G':>8} {'Time-s':>8} {'VRAM-MB':>8}")
for k, r in g.items():
    print(f"{k:<28}{len(r):>2} {ms([x['max_accuracy'] for x in r]):>13} "
          f"{r[0]['n_parameters']/1e6:>7.2f}M {r[0].get('total_flops',0)/1e9:>8.3f} "
          f"{st.mean(x.get('total_time_sec',0) for x in r):>8.0f} {st.mean(x.get('peak_vram_mb',0) for x in r):>8.0f}")
PY

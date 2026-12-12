#!/usr/bin/env bash
# 訓練基底啟動器：h1024 / heads 128 / d32 / L8（404,111,364 參數，bf16，batch 16）
# 實測 10.47 GiB VRAM、0.909 秒/步（3,962 步/小時）。batch 上限 16，32/64 已實測 OOM。
# 用法：STEPS=10000 OUT=runs/my-run ./tools/baseline_run.sh
# 三卡：DEVICE=cuda:1,cuda:2,cuda:3 BLOCKS=128 PRECISION=q4 ./tools/baseline_run.sh --blocks-per-device 48,40,40
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS="${STEPS:-10000}"
OUT="${OUT:-runs/baseline-$(date -u +%Y%m%dT%H%M%SZ)}"
DEVICE="${DEVICE:-cuda:1}"
BATCH="${BATCH:-16}"
BLOCKS="${BLOCKS:-32}"
PRECISION="${PRECISION:-bf16}"
mkdir -p "$(dirname "$OUT")"
echo "baseline -> $OUT （$STEPS 步、$DEVICE、$BLOCKS 個區塊、$PRECISION、batch $BATCH）"
exec ./.venv-cuda/Scripts/python.exe -X utf8 -m neurorsa.cli train \
  --output "$OUT" --steps "$STEPS" --device "$DEVICE" \
  --kind looped --hidden 1024 --heads 128 --blocks "$BLOCKS" --loops 8 --modulus-bits 16 \
  --precision "$PRECISION" --batch-size "$BATCH" --learning-rate 0.0003 \
  --validation-every 250 --accumulation-steps 1 --eval-relations 16 "$@"

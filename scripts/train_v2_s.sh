#!/usr/bin/env bash
# Launch YOLOX-S training on GPU0 (GPU1 serves llama.cpp — never use it).
#
# Prereqs:
#   ~/polyp/venv has torch+cuda and the YOLOX package (from ~/polyp/YOLOX)
#   dataset built by scripts/prepare_datasets.py at
#   /mnt/wd4t/smartphone-polyp-detector/work/coco_full
#
# Usage: scripts/train_v2_s.sh
set -euo pipefail
VENV="${POLYP_VENV:-$HOME/polyp/venv/bin/python}"
YOLOX="${POLYP_YOLOX:-$HOME/polyp/YOLOX}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${POLYP_OUT:-/mnt/wd4t/smartphone-polyp-detector/work/train}"

mkdir -p "$OUT"
export PYTHONPATH="${PYTHONPATH:-}:$YOLOX"
export CUDA_VISIBLE_DEVICES=0

exec "$VENV" "$YOLOX/tools/train.py" \
    -f "$REPO/training/polyp_v2_s.py" \
    -d 1 -b 16 --fp16 \
    -c "$HOME/polyp/dl/yolox_s.pth" \
    --name polyp_v2_s

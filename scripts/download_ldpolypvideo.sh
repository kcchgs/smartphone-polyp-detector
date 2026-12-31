#!/usr/bin/env bash
# Download LDPolypVideo (Ma et al., MICCAI 2021) from the official Google
# Drive mirrors linked in https://github.com/dashishi/LDPolypVideo-Benchmark
#
# Expected contents (per the paper): 160 annotated videos, 40,266 frames,
# 200 polyps, plus 103 unlabeled videos. Size is not published; allow
# >= 100 GB free on the archive drive.
#
# Usage:  scripts/download_ldpolypvideo.sh
# Requires: gdown, unzip, 7z. Resumable with gdown -c (folder download
# skips files already present).
set -euo pipefail

RAW="${SMARTPHONE_POLYP_RAW:-/mnt/wd4t/smartphone-polyp-detector/raw}"
DEST="$RAW/LDPolypVideo"
ARCHIVE_DIR="$DEST/_archives"
mkdir -p "$ARCHIVE_DIR"

PART1_FOLDER="13KwU_uZcxsl6dL-mqcs39Yb0gjU9vn3G"   # Google Drive folder (Part-1)
PART2_FILE="1pxFYO-nRd5uqdYsjs7NRkwXQMMurbWsZ"     # Google Drive file  (Part-2)

echo "== Part-1 (folder) -> $ARCHIVE_DIR =="
gdown --folder --continue "$PART1_FOLDER" -O "$ARCHIVE_DIR"

echo "== Part-2 (file) -> $ARCHIVE_DIR =="
# NOTE (2026-12-31): Part-2 is the 103 unlabeled "videos without polyps".
# gdown 6.0.0 fails on its virus-scan interstitial (no confirm token), and
# the curl confirm flow returns the same interstitial. Part-1 already holds
# the complete annotated set (Test.rar, TrainValid.rar, videos with
# polyps.zip), so a Part-2 failure must not abort extraction.
gdown --continue "$PART2_FILE" -O "$ARCHIVE_DIR" || \
  echo "WARNING: Part-2 download failed (unlabeled videos only); continuing with Part-1"

echo "== Extract archives into $DEST =="
cd "$ARCHIVE_DIR"
for a in *.zip; do [ -f "$a" ] && unzip -o -q "$a" -d "$DEST" && rm -f "$a"; done
for a in *.rar; do [ -f "$a" ] && 7z x -y -o"$DEST" "$a" >/dev/null && rm -f "$a"; done

echo "== Verification (expected: 160 annotated videos, 40,266 frames) =="
find "$DEST" -type f | wc -l
du -sh "$DEST"
find "$DEST" -maxdepth 3 -type d | sort | head -30
echo "Done. Record the archive SHA-256 values in data/datasets.csv before deleting _archives if kept."

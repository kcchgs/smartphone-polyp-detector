#!/usr/bin/env python3
"""Perceptual-hash (pHash) near-duplicate audit across dataset image dirs.

Computes a 64-bit pHash per image (32x32 grayscale -> 2D DCT -> top-left
8x8 -> median threshold) and groups images whose Hamming distance is at
most --threshold (default 5). Groups are connected components, so a chain
of near-duplicates merges into one group — treat very large groups as a
warning sign (percolation), not as ground truth.

Candidate pairs are found by bucketing on each 8-bit block of the hash:
with distance <= 5, at least 3 of the 8 blocks match exactly, so no true
pair is missed by the bucketing.

Output: a CSV with group_id,image_path and a JSON summary. Use it to
build sequence/scene-level splits for datasets that carry no patient or
video IDs (e.g. Kvasir-SEG) and to scan a merged pool for cross-dataset
duplicates (e.g. CVC-300 vs CVC-ColonDB).

Usage:
    ~/polyp/venv/bin/python scripts/dedup_phash.py \
        --root /mnt/wd4t/polyp/PolypsSet/dataset_original/train/Images \
        --out data/dedup_train.csv --threshold 5
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
_DCT_CACHE = None


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    c = np.cos((2 * x + 1) * k * np.pi / (2 * n))
    c[0, :] *= 1 / np.sqrt(2)
    return c * np.sqrt(2 / n)


def _load_gray_32(path: str) -> np.ndarray:
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS),
                              dtype=np.float64)
    except Exception:
        # Some TIFFs (e.g. CVC-ClinicDB) are unreadable by PIL.
        import cv2
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise
        return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)


def phash(path: str) -> int:
    global _DCT_CACHE
    if _DCT_CACHE is None:
        _DCT_CACHE = _dct_matrix(32)
    gray = _load_gray_32(path)
    dct = _DCT_CACHE @ gray @ _DCT_CACHE.T
    low = dct[:8, :8]
    median = np.median(low[1:, 1:])  # exclude DC term
    bits = (low > median).ravel()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def collect(root: str):
    if os.path.isfile(root):
        return [root]
    out = []
    for ext in IMG_EXTS:
        out.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
        out.extend(glob.glob(os.path.join(root, "**", f"*{ext.upper()}"), recursive=True))
    return sorted(set(out))


def find_groups(paths, hashes, threshold):
    parent = list(range(len(paths)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    buckets = defaultdict(list)
    for i, h in enumerate(hashes):
        for block in range(8):
            buckets[(block, (h >> (56 - 8 * block)) & 0xFF)].append(i)
    seen = set()
    pairs = 0
    for members in buckets.values():
        if len(members) < 2:
            continue
        for a_idx in range(len(members)):
            for b_idx in range(a_idx + 1, len(members)):
                a, b = members[a_idx], members[b_idx]
                if a == b or (a, b) in seen:
                    continue
                seen.add((a, b))
                if bin(hashes[a] ^ hashes[b]).count("1") <= threshold:
                    union(a, b)
                    pairs += 1
    groups = defaultdict(list)
    for i, p in enumerate(paths):
        groups[find(i)].append(p)
    return list(groups.values()), pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True,
                    help="image file or directory (repeatable)")
    ap.add_argument("--out", required=True, help="output CSV: group_id,image_path")
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    paths = []
    for r in args.root:
        paths.extend(collect(r))
    paths = sorted(set(paths))
    if not paths:
        print("no images found", file=sys.stderr)
        return 1
    print(f"hashing {len(paths)} images with {args.workers} workers ...")
    with Pool(args.workers) as pool:
        hashes = pool.map(phash, paths, chunksize=64)

    groups, pairs = find_groups(paths, hashes, args.threshold)
    groups.sort(key=lambda g: (-len(g), g[0]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group_id", "image_path"])
        for gid, members in enumerate(groups):
            for p in sorted(members):
                w.writerow([gid, p])
    summary = {
        "images": len(paths),
        "groups": len(groups),
        "singleton_groups": sum(1 for g in groups if len(g) == 1),
        "largest_group": len(groups[0]) if groups else 0,
        "near_duplicate_pairs": pairs,
        "threshold": args.threshold,
    }
    with open(args.out + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

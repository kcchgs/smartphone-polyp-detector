#!/usr/bin/env python3
"""Build a unified, group-aware COCO detection dataset from acquired sources.

Groups (never split across train/val/test):
  - Li et al. 2021: video_id from the source manifest
    (GIANA and CVC-300 frames excluded; see identify_li2021_sources.py)
  - Kvasir-SEG / CVC-ClinicDB: perceptual-hash near-duplicate groups
    (no patient/video IDs exist for these sets)

Output layout (outside the repo by default):
  <out>/<split>/<image>.jpg
  <out>/annotations/<split>.json   (COCO; categories: 1 = polyp)

External-test sets (CVC-ColonDB, ETIS-Larib, PolypGen C6, REAL-Colon)
are never converted here — they stay raw for unbiased evaluation.

Usage:
    ~/polyp/venv/bin/python scripts/prepare_datasets.py \
        --dataset kvasir-seg --dataset clinicdb --dataset li2021 \
        --out /mnt/wd4t/smartphone-polyp-detector/work/coco \
        [--seed 20261231] [--train 0.8] [--val 0.1]
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dedup_phash import find_groups, phash  # noqa: E402

DEFAULT_ROOTS = {
    "kvasir-seg": os.path.expanduser("~/polyp/data/Kvasir-SEG"),
    "clinicdb": "/mnt/wd4t/polyp/CVC-ClinicDB",
    "li2021": "/mnt/wd4t/polyp/PolypsSet/dataset_original",
    "ldpolypvideo": "/mnt/wd4t/smartphone-polyp-detector/raw/LDPolypVideo",
    "polypgen": "/mnt/wd4t/smartphone-polyp-detector/raw/PolypGen/PolypGen2021_MultiCenterData_v3",
}


def boxes_from_mask(mask_path: str):
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return []
    h, w = m.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats((m > 127).astype(np.uint8))
    min_area = max(30, 0.0003 * w * h)
    return [[int(s[0]), int(s[1]), int(s[2]), int(s[3])]
            for s in stats[1:] if s[4] >= min_area]


def mask_dataset(root: str, image_dir: str, mask_dir: str):
    """Yield (image_path, boxes) for a paired image/mask dataset."""
    items = []
    for name in sorted(os.listdir(image_dir)):
        stem, _ = os.path.splitext(name)
        mask = next((os.path.join(mask_dir, stem + e)
                     for e in (".tif", ".png", ".jpg", ".jpeg", ".bmp")
                     if os.path.exists(os.path.join(mask_dir, stem + e))), None)
        if mask is None:
            continue
        items.append((os.path.join(image_dir, name), boxes_from_mask(mask)))
    return items


def load_kvasir(root: str):
    return mask_dataset(root, os.path.join(root, "images"), os.path.join(root, "masks"))


def load_clinicdb(root: str):
    return mask_dataset(root, os.path.join(root, "Original"),
                        os.path.join(root, "Ground Truth"))


def load_li2021(root: str, manifest: str):
    """Return (image_path, boxes, group_key) for keep-decision frames only."""
    with open(manifest, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["decision"] == "keep"]
    items = []
    for r in rows:
        xml_path = r.get("xml") or os.path.join(
            root, r["split"], "Annotations",
            os.path.splitext(os.path.basename(r["image"]))[0] + ".xml")
        try:
            tree = ET.parse(xml_path)
        except (ET.ParseError, FileNotFoundError):
            continue
        boxes = []
        for obj in tree.getroot().iter("object"):
            b = obj.find("bndbox")
            if b is None:
                continue
            x1, y1 = int(b.findtext("xmin")), int(b.findtext("ymin"))
            x2, y2 = int(b.findtext("xmax")), int(b.findtext("ymax"))
            boxes.append([x1, y1, x2 - x1, y2 - y1])
        # Keep box-less frames too: they are negative samples, which a
        # detector needs to suppress false positives.
        items.append((r["image"], boxes, f"li2021:{r['split']}:{r['video_id']}"))
    return items


def load_ldpolypvideo(root: str):
    """Annotations/<video_id>/<frame>.txt: first line 0/1 flag, then one
    'x1 y1 x2 y2' box per line. Grouped by video_id (split by video)."""
    items = []
    for split_dir in ("TrainValid", "Test"):
        base = os.path.join(root, split_dir, split_dir)
        if not os.path.isdir(base):
            base = os.path.join(root, split_dir)
        for video_id in sorted(os.listdir(os.path.join(base, "Images"))):
            img_dir = os.path.join(base, "Images", video_id)
            ann_dir = os.path.join(base, "Annotations", video_id)
            if not os.path.isdir(img_dir) or not os.path.isdir(ann_dir):
                continue
            for name in sorted(os.listdir(img_dir)):
                if not name.lower().endswith((".jpg", ".jpeg")):
                    continue
                txt = os.path.join(ann_dir, os.path.splitext(name)[0] + ".txt")
                boxes = []
                if os.path.exists(txt):
                    lines = open(txt, encoding="utf-8").read().splitlines()
                    if lines and lines[0].strip() == "1":
                        for line in lines[1:]:
                            parts = line.split()
                            if len(parts) >= 4:
                                x1, y1, x2, y2 = map(int, parts[:4])
                                boxes.append([x1, y1, x2 - x1, y2 - y1])
                items.append((os.path.join(img_dir, name), boxes,
                              f"ldpolypvideo:{split_dir}:{video_id}"))
    return items


def load_polypgen(root: str):
    """Center-level enforced split: C1-C4 train, C5 val, C6 test (the
    split PolypGen was designed for — center holdout avoids near-duplicates).
    bbox txt: 'polyp x1 y1 x2 y2' per line; empty file = negative frame."""
    items = []
    center_split = {"C1": "train", "C2": "train", "C3": "train",
                    "C4": "train", "C5": "val", "C6": "test"}
    for center, split in center_split.items():
        img_dir = os.path.join(root, f"data_{center}", f"images_{center}")
        bbox_dir = os.path.join(root, f"data_{center}", f"bbox_{center}")
        if not os.path.isdir(img_dir):
            continue
        for name in sorted(os.listdir(img_dir)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            txt = os.path.join(bbox_dir, os.path.splitext(name)[0] + "_mask.txt")
            boxes = []
            if os.path.exists(txt):
                for line in open(txt, encoding="utf-8"):
                    parts = line.split()
                    if len(parts) >= 5:
                        x1, y1, x2, y2 = map(int, parts[1:5])
                        boxes.append([x1, y1, x2 - x1, y2 - y1])
            items.append((os.path.join(img_dir, name), boxes,
                          f"polypgen:{center}", split))
    return items


def group_by_phash(items, threshold: int = 5):
    paths = [p for p, _ in items]
    hashes = [phash(p) for p in paths]
    groups, _ = find_groups(paths, hashes, threshold)
    key = {}
    for gid, members in enumerate(groups):
        for p in members:
            key[p] = f"phash:{gid}"
    return [(p, boxes, key[p]) for p, boxes in items]


def assign_groups(group_keys, seed: int, train_frac: float, val_frac: float):
    rng = random.Random(seed)
    unique = sorted(set(group_keys))
    rng.shuffle(unique)
    n_train = int(len(unique) * train_frac)
    n_val = int(len(unique) * val_frac)
    assign = {}
    for i, g in enumerate(unique):
        assign[g] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return assign


def build(items_with_groups, out: str, seed: int, train_frac: float, val_frac: float):
    # items: (path, boxes, group) or (path, boxes, group, preset_split).
    # Preset splits (PolypGen center holdout) are honored; the rest are
    # assigned randomly by group.
    preset, free = {}, []
    for it in items_with_groups:
        p, boxes, g = it[:3]
        if len(it) > 3 and it[3] is not None:
            preset[g] = it[3]
        else:
            free.append((p, boxes, g))
    assign = dict(preset)
    assign.update(assign_groups([g for _, _, g in free], seed, train_frac, val_frac))
    splits = defaultdict(list)
    for it in items_with_groups:
        p, boxes, g = it[:3]
        splits[assign[g]].append((p, boxes, g))
    os.makedirs(out, exist_ok=True)
    for split, entries in splits.items():
        img_dir = os.path.join(out, split)
        os.makedirs(img_dir, exist_ok=True)
        coco_images, coco_anns = [], []
        ann_id = 0
        for img_id, (src, boxes, group) in enumerate(entries, 1):
            # Prefix with the group id: frame names such as 0001.jpg recur
            # across videos and would otherwise overwrite each other.
            rel = os.path.join(group.replace(":", "_"), os.path.basename(src))
            dst = os.path.join(img_dir, rel)
            im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            if im is None:
                print(f"cannot read {src}, skipping", file=sys.stderr)
                continue
            h, w = im.shape[:2]
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
            coco_images.append({"id": img_id, "file_name": rel,
                                "width": w, "height": h})
            for b in boxes:
                ann_id += 1
                coco_anns.append({"id": ann_id, "image_id": img_id, "category_id": 1,
                                  "bbox": b, "area": b[2] * b[3], "iscrowd": 0})
        ann_dir = os.path.join(out, "annotations")
        os.makedirs(ann_dir, exist_ok=True)
        with open(os.path.join(ann_dir, f"{split}.json"), "w", encoding="utf-8") as fh:
            json.dump({"info": {}, "licenses": [], "images": coco_images,
                       "annotations": coco_anns,
                       "categories": [{"id": 1, "name": "polyp"}]}, fh)
        print(f"{split}: {len(coco_images)} images, {len(coco_anns)} boxes")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", required=True,
                    choices=["kvasir-seg", "clinicdb", "li2021", "ldpolypvideo", "polypgen"])
    ap.add_argument("--out", default="/mnt/wd4t/smartphone-polyp-detector/work/coco")
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--train", type=float, default=0.8)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--manifest", default="data/li2021_source_manifest.csv")
    args = ap.parse_args()

    items = []
    if "kvasir-seg" in args.dataset:
        items.extend(group_by_phash(load_kvasir(DEFAULT_ROOTS["kvasir-seg"])))
    if "clinicdb" in args.dataset:
        items.extend(group_by_phash(load_clinicdb(DEFAULT_ROOTS["clinicdb"])))
    if "li2021" in args.dataset:
        items.extend(load_li2021(DEFAULT_ROOTS["li2021"], args.manifest))
    if "ldpolypvideo" in args.dataset:
        items.extend(load_ldpolypvideo(DEFAULT_ROOTS["ldpolypvideo"]))
    if "polypgen" in args.dataset:
        items.extend(load_polypgen(DEFAULT_ROOTS["polypgen"]))
    if not items:
        print("no items loaded", file=sys.stderr)
        return 1
    build(items, args.out, args.seed, args.train, args.val)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

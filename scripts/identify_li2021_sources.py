#!/usr/bin/env python3
"""Identify the source dataset of every frame in Li et al. 2021
(Harvard Dataverse DVN/FCBUOR, the "Wang 2021" set of the pilot paper).

Li et al. aggregated four sources, but the released Pascal VOC XMLs keep
the original extraction path in <path>, which reveals the source:

  80_Videos_Frames   -> KUMC (Kansas University Medical Center, 80 videos)
  MICCAI2017_*       -> GIANA / CVC-VideoClinicDB (EXCLUDE from training)
  CVC-300            -> CVC-ColonDB subset (EXCLUDE from training)
  Set1_Frames        -> GLRC (keep)
  NBI-Dataset        -> GLRC NBI frames (keep)

Excluding GIANA and CVC-300 frames keeps CVC-ColonDB a genuine external
test when training on this set.

Usage:
    python3 scripts/identify_li2021_sources.py \
        [--root /mnt/wd4t/polyp/PolypsSet/dataset_original] \
        [--out data/li2021_source_manifest.csv]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter

SOURCE_MAP = [
    ("80_Videos_Frames", "KUMC", "keep"),
    ("MICCAI2017", "GIANA", "exclude"),
    ("CVC-300", "CVC-300", "exclude"),
    ("Set1_Frames", "GLRC", "keep"),
    ("NBI-Dataset", "GLRC-NBI", "keep"),
]


def classify(path: str):
    for token, source, decision in SOURCE_MAP:
        if token in path:
            rest = path.split(token, 1)[1].strip("/")
            video_id = rest.split("/")[1] if "/" in rest else ""
            return source, decision, video_id
    return "UNKNOWN", "flag", ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="/mnt/wd4t/polyp/PolypsSet/dataset_original",
        help="dataset_original directory (train/validation/test)",
    )
    ap.add_argument("--out", default="data/li2021_source_manifest.csv")
    args = ap.parse_args()
    root = os.path.normpath(args.root)
    if not os.path.isdir(root):
        print(f"root not found: {root}", file=sys.stderr)
        return 1

    rows = []
    for split in ("train", "validation", "test"):
        for xml in sorted(glob.glob(os.path.join(root, split, "Annotations", "**", "*.xml"),
                                    recursive=True)):
            try:
                text = open(xml, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            m_path = re.search(r"<path>([^<]*)</path>", text)
            if not m_path:
                continue
            source, decision, video_id = classify(m_path.group(1))
            # The image mirrors the XML location: train is flat
            # (Annotations/<stem>.xml -> Images/<stem>.jpg), validation and
            # test are nested (Annotations/<idx>/<stem>.xml ->
            # Images/<idx>/<stem>.jpg). <filename> holds the
            # pre-extraction name and is unreliable.
            stem = os.path.splitext(os.path.basename(xml))[0]
            subdir = os.path.basename(os.path.dirname(xml))
            base = (os.path.join(root, split, "Images", stem) if subdir == "Annotations"
                    else os.path.join(root, split, "Images", subdir, stem))
            image = next((base + e for e in (".jpg", ".png", ".bmp", ".jpeg", "")
                          if os.path.exists(base + e)), base)
            rows.append({
                "split": split,
                "image": image,
                "xml": os.path.abspath(xml),
                "source": source,
                "decision": decision,
                "video_id": video_id,
            })

    if not rows:
        print("no XMLs found — check --root", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "image", "xml", "source", "decision", "video_id"])
        w.writeheader()
        w.writerows(rows)

    counts = Counter((r["split"], r["source"], r["decision"]) for r in rows)
    print(f"wrote {len(rows)} rows -> {args.out}")
    for (split, source, decision), n in sorted(counts.items()):
        print(f"  {split:10s} {source:12s} {decision:8s} {n}")
    keep = sum(1 for r in rows if r["decision"] == "keep")
    print(f"trainable (keep): {keep} / {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Download the Zenodo "polyp segmentation datasets" bundle (record
5579392, CC BY 4.0, 4,009,054,243 bytes) with parallel, resumable
range requests, then extract only TestDataset:

  CVC-ColonDB (380) and ETIS-Larib (196)  -> external tests
  Kvasir-SEG (100) / CVC-ClinicDB (62)    -> already acquired locally
  CVC-T (60)                               -> EndoScene test, not needed

Single connections from this machine were throttled to ~300 KB/s, so the
file is fetched in parallel chunks and re-assembled. The zip is deleted
after extraction; re-download is possible from the recorded URL/size.

Usage:
    python3 scripts/download_zenodo_polyp_bundle.py
    SMARTPHONE_POLYP_RAW=/path/to/raw python3 scripts/download_zenodo_polyp_bundle.py
"""
import hashlib
import os
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://zenodo.org/api/records/5579392/files/PolypDataset.zip/content"
EXPECTED_SIZE = 4009054243
WORKERS = 8
CHUNK = 512 * 1024 * 1024  # 512 MiB chunks


def fetch_range(start: int, end: int, dest: str) -> None:
    """Download bytes [start, end] into dest, resuming from existing size."""
    offset = 0
    if os.path.exists(dest):
        offset = os.path.getsize(dest)
        if offset >= end - start + 1:
            return
    req = urllib.request.Request(
        URL, headers={"Range": f"bytes={start + offset}-{end}"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp, open(
        dest, "ab" if offset else "wb"
    ) as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)


def download(zip_path: str) -> None:
    if os.path.exists(zip_path) and os.path.getsize(zip_path) == EXPECTED_SIZE:
        print(f"zip already complete: {zip_path}")
        return
    parts_dir = zip_path + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    jobs = []
    for i, start in enumerate(range(0, EXPECTED_SIZE, CHUNK)):
        end = min(start + CHUNK - 1, EXPECTED_SIZE - 1)
        jobs.append((start, end, os.path.join(parts_dir, f"part-{i:03d}")))
    print(f"downloading {len(jobs)} chunks with {WORKERS} workers -> {zip_path}")
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(lambda j: fetch_range(*j), jobs))
    with open(zip_path, "wb") as out:
        for _, _, part in jobs:
            with open(part, "rb") as fh:
                shutil.copyfileobj(fh, out, length=1 << 20)
    shutil.rmtree(parts_dir, ignore_errors=True)
    size = os.path.getsize(zip_path)
    if size != EXPECTED_SIZE:
        print(f"SIZE MISMATCH: {size} != {EXPECTED_SIZE}", file=sys.stderr)
        sys.exit(1)
    print(f"zip complete: {size} bytes")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    raw = os.environ.get(
        "SMARTPHONE_POLYP_RAW", "/mnt/wd4t/smartphone-polyp-detector/raw"
    )
    staging = os.path.join(raw, "_zenodo-5579392")
    os.makedirs(staging, exist_ok=True)
    zip_path = os.path.join(staging, "PolypDataset.zip")

    download(zip_path)
    digest = sha256(zip_path)
    print(f"sha256: {digest}")
    with open(zip_path + ".sha256", "w", encoding="utf-8") as fh:
        fh.write(f"{digest}  PolypDataset.zip\n")

    import zipfile

    print("extracting TestDataset only...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(staging, members=[n for n in zf.namelist() if n.startswith("TestDataset/")])
    os.remove(zip_path)

    for d in ("CVC-ColonDB", "ETIS-Larib"):
        os.makedirs(os.path.join(raw, d), exist_ok=True)

    for entry in sorted(os.listdir(os.path.join(staging, "TestDataset"))):
        src = os.path.join(staging, "TestDataset", entry)
        if not os.path.isdir(src):
            continue
        name = entry.lower()
        if "colon" in name and "db" in name:
            shutil.copytree(src, os.path.join(raw, "CVC-ColonDB"), dirs_exist_ok=True)
            print(f"-> CVC-ColonDB: {entry}")
        elif "etis" in name or "larib" in name:
            shutil.copytree(src, os.path.join(raw, "ETIS-Larib"), dirs_exist_ok=True)
            print(f"-> ETIS-Larib: {entry}")
        else:
            print(f"unmatched (kept in staging): {entry}")

    for d in ("CVC-ColonDB", "ETIS-Larib"):
        count = sum(len(files) for _, _, files in os.walk(os.path.join(raw, d)))
        print(f"{d}: {count} files")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

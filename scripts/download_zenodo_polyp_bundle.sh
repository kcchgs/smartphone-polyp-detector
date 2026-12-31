#!/usr/bin/env bash
# Download the Zenodo "polyp segmentation datasets" bundle (record 5579392,
# CC BY 4.0, 4,009,054,243 bytes). It is the PraNet-protocol bundle; only its
# TestDataset is needed here:
#   CVC-ColonDB (380) and ETIS-Larib (196)  -> external tests
#   Kvasir-SEG (100) / CVC-ClinicDB (62)    -> already acquired locally
#   CVC-T (60)                               -> EndoScene test, not needed
#
# Usage:  scripts/download_zenodo_polyp_bundle.sh
# Requires: curl, unzip. The zip is deleted after extraction; re-download
# is possible from the recorded URL and SHA-256.
set -euo pipefail

RAW="${SMARTPHONE_POLYP_RAW:-/mnt/wd4t/smartphone-polyp-detector/raw}"
STAGING="$RAW/_zenodo-5579392"
ZIP="$STAGING/PolypDataset.zip"
URL="https://zenodo.org/api/records/5579392/files/PolypDataset.zip/content"
EXPECTED_SIZE=4009054243

mkdir -p "$STAGING"

if [ ! -f "$ZIP" ]; then
  echo "== Downloading $URL =="
  curl -L --retry 3 -C - -o "$ZIP" "$URL"
fi

SIZE=$(stat -c%s "$ZIP")
echo "zip size: $SIZE (expected $EXPECTED_SIZE)"
[ "$SIZE" = "$EXPECTED_SIZE" ] || { echo "SIZE MISMATCH — refusing to extract"; exit 1; }

sha256sum "$ZIP" | tee "$STAGING/PolypDataset.zip.sha256"

echo "== Extracting TestDataset only =="
unzip -o -q "$ZIP" "TestDataset/*" -d "$STAGING"
rm -f "$ZIP"

echo "== TestDataset layout =="
find "$STAGING/TestDataset" -maxdepth 2 -type d | sort

# Place the two external-test sets under their canonical ids.
# Folder names inside the bundle are not guaranteed, so match loosely and
# report what was found instead of failing silently.
mkdir -p "$RAW/CVC-ColonDB" "$RAW/ETIS-Larib"
for d in "$STAGING/TestDataset"/*; do
  [ -d "$d" ] || continue
  name=$(basename "$d" | tr '[:upper:]' '[:lower:]')
  case "$name" in
    *colon*db*|*colondb*) cp -r "$d/." "$RAW/CVC-ColonDB/" && echo "-> CVC-ColonDB: $d" ;;
    *etis*|*larib*)        cp -r "$d/." "$RAW/ETIS-Larib/" && echo "-> ETIS-Larib: $d" ;;
    *) echo "unmatched (kept in staging): $d" ;;
  esac
done

echo "== Counts =="
find "$RAW/CVC-ColonDB" -type f | wc -l
find "$RAW/ETIS-Larib" -type f | wc -l
echo "Done."

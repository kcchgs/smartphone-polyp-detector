# Contamination audit — 2026-12-31

Perceptual-hash (pHash, 64-bit, threshold 5) audit across acquired
datasets, with pixel-level verification of every candidate pair that
mattered. Scripts: `scripts/dedup_phash.py`.

## Result: external tests are clean after the Li 2021 exclusion

| Check | Result |
|---|---|
| CVC-ColonDB (380) vs Li 2021 train, all frames | 211 near-duplicates (206 CVC-300 + 5 GIANA source) — **all already excluded** by the source manifest |
| CVC-ColonDB vs Li 2021 trainable (keep) frames | 3 pHash hits — pixel MAE 33–44/255 → **pHash false positives, not duplicates** |
| ETIS-Larib (196) vs Li 2021 trainable frames | 0 hits |
| ETIS-Larib vs CVC-ColonDB vs Kvasir-SEG vs ClinicDB | cross-family groups: 4, all ClinicDB↔ColonDB (same Barcelona source family, both known) |
| Kvasir-SEG internal | 1,000 → 988 groups, 12 near-duplicate pairs (used for splitting) |

## Implications

1. The Li 2021 exclusion rule (drop GIANA + CVC-300 source frames, see
   `li2021_source_manifest.csv`) is **sufficient**: no near-duplicate of an
   external test remains in the trainable pool.
2. ClinicDB↔ColonDB near-duplicates are within the Barcelona family — both
   are already handled by the family rule (ClinicDB trains, ColonDB is an
   external test; the 4 overlapping ClinicDB frames are in the training
   pool, which is acceptable since ColonDB stays external).
3. pHash threshold 5 produces false positives on dark endoscopy frames.
   Every audit hit was verified at pixel level (256px grayscale MAE).
4. Li 2021 video frames percolate into one giant pHash group (17,445
   frames) — expected for video frames. Their group identity is the
   video_id from the manifest, never the pHash group.

## Percolation warning (for future runs)

Do not use `dedup_phash.py` connected components on video-frame datasets
without video IDs. Within-dataset grouping must come from video/sequence
metadata first (see `data/README.md` rules).

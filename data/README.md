# Data registry

Raw datasets are never committed to this repository. They are stored on the
archive drive at `/mnt/wd4t/smartphone-polyp-detector/raw/<dataset-id>/` and
tracked in [`datasets.csv`](datasets.csv).

## Rules

1. **Split by sequence / patient / center, never by frame.** Frame-level
   random splits leak near-duplicates between train and test (measured
   Dice inflation of +0.097 on CVC-ClinicDB with image-level splitting).
2. **Families are single pools.** Barcelona (ClinicDB, ColonDB, EndoScene,
   CVC-300, VideoClinicDB/GIANA) and Kvasir (Kvasir-SEG, HyperKvasir,
   Kvasir-Sessile) share source hospitals/videos. Hold out whole families
   or centers for external validation.
3. **Li et al. 2021 (DVN/FCBUOR) is an aggregate.** It contains
   GIANA/CVC-VideoClinicDB and CVC-ColonDB frames. Exclude those sources
   from training so CVC-ColonDB stays a genuine external test.
4. **No patient/video IDs in Kvasir-SEG.** Group near-duplicates with
   perceptual hashing (pHash) before splitting, as in `~/polyp/prep.py`.
5. **External tests are never trained on:** CVC-ColonDB, ETIS-Larib,
   PolypGen C5/C6, REAL-Colon (video evaluation only).

## Acquisition

- Download scripts live in [`../scripts/`](../scripts/).
- PolypGen requires a free Synapse account (manual step, documented in the
  script).
- SUN-SEG video frames require an email request to the SUN authors; the
  annotations are free on Google Drive.
- ASU-Mayo Clinic is request-only and copyrighted — not planned.

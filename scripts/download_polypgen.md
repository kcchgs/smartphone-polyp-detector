# PolypGen acquisition (manual — Synapse account required)

PolypGen (Ali et al., Sci Data 2023, DOI 10.7303/syn26376615) is CC BY 4.0,
research/education only. Download is behind a free Synapse account.

1. Create a free account at https://www.synapse.org/
2. Open https://doi.org/10.7303/syn26376615 and download the dataset
   (newer release: `syn45200214`).
3. Alternatively, sequence videos are linked from the GitHub repo
   https://github.com/DebeshJha/PolypGen (Google Drive).
4. Extract into `/mnt/wd4t/smartphone-polyp-detector/raw/PolypGen/`.
5. Record the download date and file count in `data/datasets.csv`
   (change `local_status` to ACQUIRED).

Layout to expect: `Positive/Single_Frames_centre_Split`,
`Positive/Sequence_Frames`, `Negative/` (negative sequences `seq20_neg`–`seq23_neg`).

Plan: train on centers C1–C4, validate on C5, hold out C6 as an external test.

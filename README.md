# Smartphone Polyp Detector (v2)

Open-source, real-time colonic polyp detection for Android smartphones.
Research use only. This is a research prototype, not a medical device.

## Status

Rebuilding the 2025 pilot study (`kcchgs/polyp_detector`, J Med Artif Intell
2025;8:49) on current tooling:

- **Training**: PyTorch (no TensorFlow — TF 2.22 entered maintenance mode in
  December 2026; `tf.lite` was replaced by LiteRT).
- **Deployment**: LiteRT (`.tflite`) on Android, INT8-quantized, with automatic
  CPU / GPU / NPU delegate selection.
- **Design target**: detection accuracy first, with a lower bound of
  15–20 FPS on a Galaxy S9 (CPU/GPU delegate) and a larger model on devices
  with NPU support.

The original repository is frozen as the paper artifact. The Jetson Xavier
experiment in `~/polyp` is a separate reference project, not merged here.

## Data

Raw datasets are **never committed**. They live on the local archive drive
(`/mnt/wd4t/smartphone-polyp-detector/raw/`) and are described in
[`data/datasets.csv`](data/datasets.csv) and [`data/README.md`](data/README.md).
Download scripts are in [`scripts/`](scripts/).

Key contamination rule: the Li et al. 2021 Harvard Dataverse set
(DOI 10.7910/DVN/FCBUOR, the "Wang 2021" set of the pilot paper) aggregates
GIANA/CVC-VideoClinicDB, CVC-ColonDB, GLRC and KUMC. When training on it,
ColonDB and GIANA-source frames must be excluded so that CVC-ColonDB remains
a genuine external test.

## Publication (pilot study)

> Kim YB. Smartphone-based polyp detection: a first step towards an
> open-source AI framework. *J Med Artif Intell.* 2025;8:49.
> doi:10.21037/jmai-24-310

If you use this software, please cite the paper above.

## License

Code is licensed under the [Apache License 2.0](LICENSE).
Datasets and pretrained models keep their own licenses — see the data registry.

# CarbonGlobe – IEEE Big Data Cup 2026

**Author:** Dongyul Jang (Independent Researcher, Republic of Korea)

**Paper:** A CatBoost–Swish Ensemble for Long-Horizon Forest Emulation

**Competition:** [CarbonGlobe AI Emulation Challenge — IEEE Big Data Cup 2026](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge)

## Competition Result

**Top-8 Winner** (7th out of 288 teams) · Solo entry

[Official final results announcement](https://drive.google.com/file/d/19DBSnxRfPDQcO3ZUI9TVXsejs5o6WPwr/view)
· [PDF copy](docs/CarbonGlobe_Final_Results_2026.pdf)

![Dongyul Jang — 2026 IEEE Big Data Cup AI Emulation Challenge, Top-8 Winner](docs/IEEE_Big_Data_Cup_2026_Top8_Dongyul_Jang.png)

## Availability

The official submission can be reproduced from the code, four checkpoints, and preprocessing assets in this repository. The model is a fixed 50:50 average of a two-stage CatBoost cascade and a joint-output Swish DNN.

This release includes the tested preprocessing and checkpoint-inference pipeline, together with [original training sources, configurations, and logs](training/README.md) checked against the selected checkpoints. The historical training scripts retain their original Linux paths and experiment dependencies. Original competition datasets are not redistributed.

## Setup

Use Python 3.10 in a separate environment:

```bash
git clone https://github.com/JangDongyul123/CarbonGlobe-IEEE-BigDataCup-2026.git
cd CarbonGlobe-IEEE-BigDataCup-2026
conda create -n carbonglobe python=3.10
conda activate carbonglobe
python -m pip install -r requirements.txt
python verify_package.py
```

The reference run used Windows, Python 3.10.21, NumPy 1.26.4, SciPy 1.15.3, PyTorch 2.6.0+cu124, and CatBoost 1.2.10. Inference ran on the CPU; a GPU is not required. The expected hashes provide a check for numerical differences across environments.

## Competition inputs

Obtain the original files through the [competition data page](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge/data) and arrange them as follows:

```text
DATA/
  data_global/
    glob_X_fea.npy
    glob_Y001.npy
    glob_Y010.npy
    ...
    glob_Y500.npy
  public/
    test_ssp126.npz
    test_ssp585.npz
```

All 15 age files are required: `001, 010, 020, 030, 050, 070, 100, 150, 200, 250, 300, 350, 400, 450, 500`. File sizes and SHA256 hashes are listed in `RAW_INPUTS_SHA256.json`. Keep the arrays in their original form. Allow several GB of free RAM in addition to the disk space needed for the input files.

## Reproduce the submission

Run from the repository directory, using a new output folder:

```bash
python reproduce.py --raw-root /path/to/DATA --output /path/to/NEW_RUN --device cpu
python verify_output.py --output /path/to/NEW_RUN
```

On Windows, replace the example paths with paths such as `D:/CarbonGlobe/DATA` and `D:/CarbonGlobe/NEW_RUN`.

The script reads the raw inputs, rebuilds five model-input arrays, checks their archived hashes, loads the four checkpoints, and writes:

```text
004_CatBoost_CUM_ABOVE_YEAR1_Hard2_DNN_50_50.csv
```

The expected output contains **185,130 rows**, in the original submission order, with SHA256:

```text
42b44d82c785087e071e10e0fb09625844bfe47294f8bf732399a4a57e077c2a
```

The historical development errors on the preserved 5,416-site / 81,240-record partition are:

| Normalized MSE | Value |
| --- | ---: |
| Height | 0.010240978852008963 |
| AGB | 0.00907505971804796 |
| Joint | 0.009658019285028461 |

`PREPROCESSING_VERIFICATION.json`, `COMPLETE.json`, and `OUTPUT_VERIFICATION.json` record the checks for each run. A check of the public package is recorded in [docs/reproduction_check.json](docs/reproduction_check.json).

## Files

| File or directory | Purpose |
| --- | --- |
| `reproduce.py` | Raw-input preprocessing and checkpoint inference |
| `verify_package.py` | Check packaged files against `PACKAGE_MANIFEST.json` |
| `verify_output.py` | Check CSV hash, row order, IDs, and finite nonnegative predictions |
| `requirements.txt` | Numerical library versions |
| `assets/cat_height.cbm`, `assets/cat_agb.cbm` | CatBoost Height-to-AGB cascade |
| `assets/coordinates.pt`, `assets/control.pt` | DNN checkpoints for the coordinate and coordinate-free routes |
| `assets/dnn_stats.npz`, `assets/tree_stats.npz` | Saved feature scalers |
| `assets/coordinates.npz`, `assets/split_rows.npz` | Coordinate metadata and historical development split |
| `assets/co2_feature_mapping.json` | Saved feature mapping and Hard2 bounds |
| `assets/dnn_preprocessing.json` | Archived metadata; this replay reads its `initial_offset` and `initial_scale` fields for SSP calibration |
| `assets/sample_submission.csv` | Row-order template with zero placeholders, generated from the ID format |
| `ASSETS_SHA256.json` | Checkpoint and preprocessing-asset hashes |
| `EXPECTED_INPUTS.json` | Expected hashes of the five rebuilt model-input arrays |
| `EXPECTED_OUTPUT.json` | Expected submission filename, row count, and hash |
| `RAW_INPUTS_SHA256.json` | Original competition-input file sizes and hashes |

The DNN retains the submitted mixed CO₂/disturbance summaries and Hard2 inference bounds. The checkpoints and preprocessing assets are unchanged. Historical workspace paths in `EXPECTED_INPUTS.json` identify archived arrays; they do not need to exist on your machine.

## Training history

The two DNN routes each logged 201 epochs and selected epoch 101. CatBoost trained for 5,000 iterations per target and retained 5,000 Height trees and 4,996 AGB trees. The archived selected checkpoints match the four released assets byte for byte.

See [training/README.md](training/README.md) for the source and log files, verification results, and limits of the training audit. To check the published records:

```bash
python training/verify_lineage.py
```

## Disclaimer

This is an independent research repository and is not an official repository of CarbonGlobe, IEEE, or the competition organizers.

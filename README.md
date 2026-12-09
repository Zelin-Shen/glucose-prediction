# Short-Term Blood Glucose Prediction with Machine Learning and Deep Learning in Simulated and Real-World Environments

**Author: Zelin Shen** ([GitHub](https://github.com/Zelin-Shen) | [Google Scholar](https://scholar.google.com/citations?user=D6zIduEAAAAJ))

Official code repository for two published papers:

> **Zelin Shen.** *Advancing Short-Term Blood Glucose Prediction through Machine Learning and Deep Learning Models in Simulated and Real-World Environments.* **ISAIMS 2025** (Oral).
> *Awards: **Best Paper Honorable Award**, **Best Oral Presentation**; indexed by **EI** (Engineering Village).*
>
> **Zelin Shen.** *Benchmarking Machine Learning and Deep Learning Models for 60-min Ahead Blood Glucose Prediction in Type 1 Diabetes with Simulated and Clinical Data.* **AIBDF 2025** (Oral).
> *Awards: **Best Paper Honorable Award**, **Excellent Oral Presentation**; indexed by **EI** (Engineering Village).*

This repository implements and compares **machine learning** (Ridge, Random Forest, LightGBM) and **deep learning** (LSTM, GRU, Transformer) models for short-term (30-min and 60-min horizon) blood glucose level (BGL) prediction, evaluated in both **simulated** and **real-world clinical** environments for Type 1 Diabetes management. The 30-min and 60-min experiment suites correspond to the two papers above: the ISAIMS 2025 paper covers the 30-min prediction task, and the AIBDF 2025 paper presents the 60-min benchmark.

## Highlights

- **Two published conference papers** (both single-author), each recognized with a **Best Paper Honorable Award** and **EI indexing**.
- **Dual environments**: experiments on the clinical **OhioT1DM-2018** dataset and **UVa/Padova simulator** data.
- **Dual horizons**: 30-minute and 60-minute prediction tasks.
- **Six models compared**: three ML baselines (Ridge, Random Forest, LightGBM) and three DL models (LSTM, GRU, Transformer), evaluated per patient in both environments. The ML and DL pipelines are not a controlled head-to-head comparison; see [Known Limitations](#known-limitations).
- **Patient-level evaluation**: per-patient detailed prediction curves in addition to aggregate metrics.

## Results Reported in the Papers

Mean ± SD across patients on the test sets, as published in the papers. RMSE and MAE are in mg/dL. These are the numbers reported in the papers; for post-publication checks and caveats, see [Known Limitations](#known-limitations).

### Clinical data (OhioT1DM-2018, 6 patients)

**30-minute horizon** (ISAIMS 2025)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Ridge | 24.75 ± 3.35 | 16.69 ± 1.56 | 0.8051 ± 0.0296 |
| Random Forest | 20.40 ± 2.14 | 14.10 ± 1.42 | 0.8626 ± 0.0412 |
| LightGBM | 20.31 ± 2.10 | 14.07 ± 1.43 | 0.8633 ± 0.0426 |
| LSTM | **18.37 ± 1.75** | 12.79 ± 1.20 | **0.8856 ± 0.0386** |
| GRU | 18.57 ± 1.76 | **12.74 ± 1.19** | 0.8825 ± 0.0408 |
| Transformer | 20.01 ± 2.26 | 14.02 ± 1.25 | 0.8647 ± 0.0453 |

**60-minute horizon** (AIBDF 2025)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Ridge | 35.61 ± 2.78 | 26.22 ± 2.15 | 0.5910 ± 0.0709 |
| Random Forest | 32.71 ± 2.05 | 24.07 ± 1.95 | 0.6473 ± 0.0975 |
| LightGBM | 32.57 ± 2.29 | 23.82 ± 2.04 | 0.6501 ± 0.0980 |
| LSTM | 32.18 ± 1.24 | 23.38 ± 1.32 | 0.6536 ± 0.1138 |
| GRU | **30.90 ± 1.52** | **22.58 ± 0.90** | **0.6804 ± 0.1036** |
| Transformer | 33.82 ± 1.92 | 24.65 ± 1.05 | 0.6195 ± 0.1197 |

### Simulated data (UVa/Padova, 3 virtual adult patients)

**30-minute horizon** (ISAIMS 2025)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Ridge | 7.85 ± 0.45 | 5.89 ± 0.29 | 0.9533 ± 0.0095 |
| Random Forest | 8.70 ± 0.49 | 6.42 ± 0.34 | 0.9427 ± 0.0109 |
| LightGBM | 8.58 ± 0.51 | 6.36 ± 0.34 | 0.9443 ± 0.0105 |
| LSTM | **7.42 ± 0.37** | **5.53 ± 0.23** | **0.9582 ± 0.0086** |
| GRU | 7.47 ± 0.39 | 5.66 ± 0.23 | 0.9576 ± 0.0084 |
| Transformer | 8.99 ± 0.49 | 6.70 ± 0.36 | 0.9388 ± 0.0116 |

**60-minute horizon** (AIBDF 2025)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Ridge | 18.46 ± 1.78 | 12.07 ± 1.24 | 0.7461 ± 0.0333 |
| Random Forest | 17.80 ± 2.05 | 11.91 ± 1.16 | 0.7661 ± 0.0193 |
| LightGBM | 17.27 ± 2.06 | 11.56 ± 1.18 | 0.7800 ± 0.0163 |
| LSTM | **16.77 ± 1.86** | **10.98 ± 0.94** | **0.7920 ± 0.0181** |
| GRU | 16.85 ± 1.94 | 11.02 ± 0.90 | 0.7906 ± 0.0161 |
| Transformer | 17.22 ± 1.97 | 11.52 ± 1.23 | 0.7811 ± 0.0171 |

*Per-patient simulated-environment metric tables for both horizons are in `results/`.*

## Repository Structure

```
glucose-prediction/
├── notebooks/                      # Experiment notebooks (outputs cleared)
│   ├── data_loading_ohiot1dm.ipynb     # OhioT1DM-2018 XML parsing & feature extraction
│   ├── data_simulation_pytorch.ipynb   # UVa/Padova simulator data handling (PyTorch)
│   ├── real_data_dl_30min.ipynb        # DL models on clinical data, 30-min horizon
│   ├── real_data_dl_60min.ipynb        # DL models on clinical data, 60-min horizon
│   ├── simulated_env_30min.ipynb       # DL models on simulated data, 30-min horizon
│   ├── simulated_env_60min.ipynb       # DL models on simulated data, 60-min horizon
│   ├── ml_ridge_30_60min.ipynb         # Ridge baseline, 30 & 60-min
│   ├── ml_randomforest_30_60min.ipynb  # Random Forest, 30 & 60-min
│   ├── ml_lightgbm_30_60min.ipynb      # LightGBM, 30 & 60-min
│   └── model_visualization_*.ipynb     # Prediction curve plotting
├── models/                         # Trained PyTorch weights (LSTM / GRU / Transformer)
├── results/
│   ├── metrics_summary_simulated_*.csv      # Per-patient RMSE / MAE / R² (simulated)
│   ├── detailed_model_summary_simulated_*.csv
│   ├── experiment_summary_simulated_*.json
│   └── figures/                             # Prediction curves, 30-min & 60-min, real & simulated
├── data_docs/
│   └── ohiot1dm_reference.txt      # Dataset citations
├── requirements.txt
├── LICENSE
└── README.md
```

## Result Preview

### Clinical data (OhioT1DM) — 60-minute horizon

| LSTM | GRU | Transformer |
|---|---|---|
| ![60-min LSTM](results/figures/preview/real_60min_LSTM_all_patients.jpg) | ![60-min GRU](results/figures/preview/real_60min_GRU_all_patients.jpg) | ![60-min Transformer](results/figures/preview/real_60min_Transformer_all_patients.jpg) |

### Clinical data (OhioT1DM) — 30-minute horizon

| LSTM | GRU | Transformer |
|---|---|---|
| ![30-min LSTM](results/figures/preview/real_30min_LSTM_all_patients.jpg) | ![30-min GRU](results/figures/preview/real_30min_GRU_all_patients.jpg) | ![30-min Transformer](results/figures/preview/real_30min_Transformer_all_patients.jpg) |

### Simulated environment (UVa/Padova)

| 30-minute horizon | 60-minute horizon |
|---|---|
| ![Simulated 30-min](results/figures/preview/simulated_30min_patient1.jpg) | ![Simulated 60-min](results/figures/preview/simulated_60min_patient1.jpg) |

*Downscaled previews are shown above for fast page loading. Full-resolution figures — including per-patient detail plots for all six clinical patients — are in [`results/figures/`](results/figures/).*

## Datasets

### OhioT1DM-2018 (real-world clinical data)

Blood glucose levels (CGM), insulin doses and life-event annotations of 6 patients (IDs 559, 563, 570, 575, 588, 591), 8 weeks each.

> Marling C, Bunescu R. *The OhioT1DM Dataset for Blood Glucose Level Prediction: Update 2020.* CEUR Workshop Proceedings, Vol-2675, 2020. [PDF](https://ceur-ws.org/Vol-2675/paper11.pdf)

The dataset must be requested from the [BGLP Challenge site](https://sites.google.com/view/kdhd-2018/bglp-challenge) — due to its license, **clinical data files are not included in this repository**.

### UVa/Padova Simulator (simulated environment)

Three virtual adult patients (`adult360_1/2/3`) generated from the UVa/Padova Type 1 Diabetes simulator. Simulator output files are likewise **not redistributed** here; they can be regenerated with the simulator or obtained per its license.

## Environment

```
pip install -r requirements.txt
```

Core dependencies: PyTorch, LightGBM, scikit-learn, pandas, numpy, matplotlib, seaborn, scipy, shap, optuna (see `requirements.txt`).

## Usage

1. Obtain OhioT1DM-2018 from the challenge site and place the XML files under `data/OhioT1DM-2018/Training/` and `data/OhioT1DM-2018/Testing/` (as in the original archive layout). For the simulated experiments, place the UVa/Padova simulator output files (`adult360_1.mat`, `adult360_2.mat`, `adult360_3.mat`) under `data/simulated/`.
2. Run `notebooks/data_loading_ohiot1dm.ipynb` to build the base train/test tables.
3. The ML notebooks (`ml_*`) read `train/val/test_enhanced_processed.csv` from the working directory. The feature-engineering script that produced these files is **not included** in this repository; the ML results in `results/` were obtained with those tables and cannot be reproduced from the base tables alone. The DL notebooks (`real_data_dl_*`) consume the base tables directly.
4. Run the model notebooks (`real_data_dl_*`, `ml_*`, `simulated_env_*`).
5. Compare against the shipped metrics in `results/`.

> **Note**: the DL notebooks save/load checkpoints under `save_model/`; the trained weights shipped in this repo live in `models/` — symlink or copy them accordingly if you want to skip retraining.

## Citation

If this work is useful to your research, please cite the paper:

```bibtex
@inproceedings{shen2025advancing,
  title     = {Advancing Short-Term Blood Glucose Prediction through Machine Learning
               and Deep Learning Models in Simulated and Real-World Environments},
  author    = {Shen, Zelin},
  booktitle = {2025 6th International Symposium on Artificial Intelligence for Medical Sciences (ISAIMS)},
  note      = {Best Paper Honorable Award; Best Oral Presentation; EI indexed},
  year      = {2025}
}

@inproceedings{shen2025benchmarking,
  title     = {Benchmarking Machine Learning and Deep Learning Models for 60-min Ahead
               Blood Glucose Prediction in Type 1 Diabetes with Simulated and Clinical Data},
  author    = {Shen, Zelin},
  booktitle = {2025 5th International Symposium on Artificial Intelligence and Big Data (AIBDF)},
  note      = {Best Paper Honorable Award; Excellent Oral Presentation; EI indexed},
  year      = {2025}
}
```

## Known Limitations

- **No data redistribution.** The OhioT1DM-2018 and UVa/Padova datasets are not included and must be obtained from their respective providers. Per-sample prediction files with ground-truth values were removed from this repository; only aggregated metrics remain under `results/`.
- **ML feature engineering not included.** The script that built the `*_enhanced_processed.csv` tables for the ML baselines is not part of this repository, so the ML results cannot be regenerated from the base tables alone.
- **Checkpoint restore fix (2026-12).** The real-data DL notebooks originally saved the best-epoch weights with `state_dict().copy()`, a shallow copy that lets the optimizer overwrite the stored tensors in place. It has been replaced with a per-tensor `clone()`. The weights shipped under `models/` and the real-data DL metrics in `results/` were produced **before** this fix; re-running the notebooks will produce updated numbers.
- **Not a controlled comparison.** ML and DL pipelines differ in sample filtering, feature sets and metric aggregation; results across the two families are not directly comparable.
- **Zero-filled ML evaluation rows.** The ML pipeline resamples raw samples onto a 5-minute grid; rows inside a gap of up to 30 minutes retain `glucose = 0` while the future target is a real measurement. The clinical test table contains 136 such rows (529 in train, 130 in validation). On these rows the 30-min LightGBM RMSE is 58.95; excluding them changes the per-patient mean RMSE from 20.31 to 19.65 (60-min: 32.57 to 32.21). The paper's forward-filling description (Section 2.2.3) does not match this behavior. The DL pipeline is not affected because its windows are built on interpolated, gap-checked sequences.
- **Post-publication persistence check.** Neither paper reports a persistence baseline. A post-publication, zero-order check (predict the last observed value), recomputed on the same clinical test split with a strict no-gap rule, gives RMSE **22.57 ± 2.48** at 30 minutes and **36.77 ± 3.29** at 60 minutes. Against this check, the reported LSTM (18.37) and GRU (30.90) results correspond to improvements of approximately 18% and 16%, respectively. These values are a retrospective sensitivity check, not results reported in the papers.

## License

Source code is released under the [MIT License](LICENSE). Datasets referenced above remain under their original licenses.

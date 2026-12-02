# A Leak-Free Asymmetric Riemannian Ensemble Framework for Acute Stroke Motor Imagery EEG Decoding

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Poetry](https://img.shields.io/badge/Dependency-Poetry-60A5FA.svg)](https://python-poetry.org/)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2.svg)](https://mlflow.org/)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Status: Under Review](https://img.shields.io/badge/Paper-Under%20Review-orange.svg)](#citation)

Official reproducible implementation of **"A Leak-Free Asymmetric Riemannian Ensemble Framework for Acute Stroke Motor Imagery EEG Decoding"** (*currently under review*).

This repository provides a **strictly leak-free, modular, and reproducible benchmarking pipeline** for binary motor imagery (MI) electroencephalography (EEG) decoding in acute ischemic stroke patients ($N = 50$). It combines an augmented Euclidean spatial-filtering branch (**FBCSP-ASP** with PSO optimization) and an unaugmented Riemannian manifold branch (**FBRiemann** tangent-space projection) via equal-weight soft voting, achieving **2.77 ms** single-trial inference latency on CPU.

---

## Architecture Overview

![Asymmetric Riemannian Ensemble Pipeline](assets/pipeline_architecture.jpg)

*Figure 1: End-to-end strictly leak-free Asymmetric Riemannian Ensemble pipeline. All fitted operations—augmentation, CSP/ASP optimization, mutual information selection, Riemannian Fréchet mean estimation, standardization, and sLDA fitting—are strictly isolated inside each cross-validation fold.*

---

## Key Highlights

- **Strict Leakage-Free Validation:** Eliminates pre-split augmentation, global scaling, and test-informed feature selection that inflate reported accuracies in prior stroke BCI studies.
- **Asymmetric Dual-Branch Fusion:** Applies lesion-conditioned time-domain augmentation (`AVG + NS`) exclusively to the Euclidean branch (`FBCSP-ASP`) while preserving intrinsic SPD covariance geometry on the unaugmented Riemannian branch (`FBRiemann`).
- **Clinical Utility & Real-Time Speed:** Expands statistically above-chance control ($\ge 65\%$ binomial threshold) from **22% (11/50)** to **38% (19/50)** of patients with **1.72 s** calibration time and **2.77 ms** per-trial CPU inference latency.
- **Full Reproducibility:** Modular SOLID architecture with **Poetry** dependency management, **MLflow** experiment tracking, and automated figure/table generation scripts.

---

## Benchmark Results ($N = 50$ Acute Stroke Cohort)

| Stage | Configuration | Routing | Augmentation | Accuracy (%) | Kappa ($\kappa$) | Infer (ms/trial) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | Naive FBCSP | All (30 Ch) | None | 53.63 ± 11.61 | 0.073 | — |
| 1 | Base FBCSP (Baseline) | Base (9 Ch) | None | 57.21 ± 13.14 | 0.144 | — |
| 5 | FBRiemann Branch | Smart | None | 60.03 ± 13.57 | 0.201 | — |
| **8** | **Final Asymmetric Ensemble (60/40 Shuffle-Split)** | **Smart** | **Euclidean Only** | **60.59 ± 14.00** | **0.212** | **2.77** |
| **8** | **Final Asymmetric Ensemble (Sequential 10-Fold CV)** | **Smart** | **Euclidean Only** | **63.55** | **0.271** | **2.77** |

---

## Paper-to-Code Mapping

To facilitate transparent peer review and independent verification, every methodological and analytical component in the manuscript maps directly to a dedicated module:

| Manuscript Section | Source Module / Script | Description |
| :--- | :--- | :--- |
| **Section 3.2** (Preprocessing & Filter-Bank) | `src/stroke_bci/preprocessing/eeg_preprocessor.py` | Stateless CSD transformation, 7-band FIR (`firwin2`), epoching `[0.5, 3.0] s` |
| **Section 3.3** (Anatomy-Informed Routing) | `src/stroke_bci/routing/clinical_selector.py` | Base (9 Ch), Brainstem/Cerebellar (5 Ch), and Hemispheric smart routing |
| **Section 3.4** (Lesion-Conditioned Augmentation) | `src/stroke_bci/augmentation/` | In-fold `AVG + NS` for hemispheric strokes; `Identity` for brainstem/cerebellar |
| **Section 3.5.1** (Euclidean Branch: FBCSP-ASP) | `src/stroke_bci/features/fbcsp.py`, `fbcsp_asp.py` | Ledoit–Wolf CSP + PSO-optimized ASP filters + in-fold MI selection (`K=16`) |
| **Section 3.5.2** (Riemannian Branch: FBRiemann) | `src/stroke_bci/features/fbriemann.py` | Ledoit–Wolf SPD covariances + affine-invariant tangent-space projection |
| **Section 3.6** (Asymmetric Ensemble & Fusion) | `src/stroke_bci/strategies/dual_branch.py` | Asymmetric branch fitting + sLDA + 50/50 soft voting |
| **Table 1** (Ablation Stages 0–8) | `src/stroke_bci/strategies/registry.py` | Unified registry for all 9 ablation configurations |
| **Section 3.6 & 4.2** (Leak-Free CV Harness) | `src/stroke_bci/evaluation/runner.py`, `splitters/` | Strict in-fold isolation across Shuffle-Split and Sequential 10-Fold CV |
| **Section 4.1 & 4.3** (Table 1, Figs. 1 & 3) | `scripts/generate_ablation_figures.py` | Ablation summary table, distribution boxplot, and subject-level profiling chart |
| **Section 4.4** (Table 4, Figs. 4 & 5) | `scripts/analyze_clinical_metadata.py` | Spearman correlations, T-tests/ANOVA, multivariable OLS/GLM, and RF importance |

---

## Project Structure

```text
Stroke-MI-BCI-Asymmetric-Riemannian-Ensemble/
├── main.py                              # CLI entry point for running experiments
├── pyproject.toml                       # Poetry dependencies and build config
├── assets/
│   └── pipeline_architecture.jpg
├── data/
│   ├── participants.csv
│   ├── task-motor-imagery_events.csv
│   └── edffile/                         # Extracted Figshare EDF files (gitignored)
├── scripts/
│   ├── generate_ablation_figures.py     # Generates Table 1, Fig. 1, Fig. 3
│   └── analyze_clinical_metadata.py     # Generates clinical stats, GLM, RF, heatmaps
├── src/stroke_bci/                      # Modular core package (SOLID)
│   ├── augmentation/
│   ├── evaluation/
│   ├── features/
│   ├── preprocessing/
│   ├── routing/
│   ├── splitters/
│   └── strategies/
└── results/                             # Experiment CSVs, tables/, and figures/
```

---

## Installation

This project uses **Poetry** for deterministic dependency management (Python `>=3.12, <3.15`).

```bash
# 1. Clone the repository
git clone [https://github.com/Am1rMahd1/Stroke-MI-BCI-Asymmetric-Riemannian-Ensemble.git](https://github.com/Am1rMahd1/Stroke-MI-BCI-Asymmetric-Riemannian-Ensemble.git)
cd Stroke-MI-BCI-Asymmetric-Riemannian-Ensemble

# 2. Install dependencies via Poetry
poetry install

# 3. Activate the virtual environment (optional)
poetry shell
```

---

## Dataset Setup

This study uses the publicly available **Acute Stroke Motor Imagery EEG Dataset** (Liu et al., *Scientific Data*, 2024; Figshare DOI: [`10.6084/m9.figshare.21679035.v5`](https://doi.org/10.6084/m9.figshare.21679035.v5)).

1. Download the following files directly from Figshare:
    - **EEG Recordings (`edffile.zip`):** [Direct Download](https://figshare.com/ndownloader/files/38516654)
    - **Participant Metadata (`participants.tsv`):** [Direct Download](https://figshare.com/ndownloader/files/42345150)
    - **Event Markers (`task-motor-imagery_events.tsv`):** [Direct Download](https://figshare.com/ndownloader/files/38516084)

2. Extract `edffile.zip` and place the files into the `data/` directory as follows (convert `.tsv` to `.csv` if needed, or keep the provided CSV metadata in `data/`):

```text
data/
├── participants.csv
├── task-motor-imagery_events.csv
└── edffile/
    ├── sub-01/eeg/sub-01_task-motor-imagery_eeg.edf
    ├── ...
    └── sub-50/eeg/sub-50_task-motor-imagery_eeg.edf
```

---

## Running Experiments & Reproducing Results

### 1. Run the Final Asymmetric Ensemble (Stage 8 — 60/40 Shuffle-Split)

```bash
poetry run python main.py \
  --data-dir data/edffile \
  --participants data/participants.csv \
  --events data/task-motor-imagery_events.csv \
  --splitter intra_shuffle \
  --stages 8 \
  --output results/stage8_shuffle.csv
```

### 2. Reproduce the Full Ablation Study (Table 1 — Stages 0 to 8)

```bash
poetry run python main.py \
  --data-dir data/edffile \
  --participants data/participants.csv \
  --events data/task-motor-imagery_events.csv \
  --splitter intra_shuffle \
  --stages 0 1 2 3 4 5 6 7 8 \
  --output results/ablation_full.csv
```

### 3. Run Sequential 10-Fold Stratified CV (Table 3)

```bash
poetry run python main.py \
  --data-dir data/edffile \
  --participants data/participants.csv \
  --events data/task-motor-imagery_events.csv \
  --splitter intra_kfold \
  --stages 8 \
  --output results/stage8_kfold.csv
```

### 4. Generate Manuscript Tables, Figures & Clinical Metadata Analysis

After generating `results/ablation_full.csv`, run the analysis scripts to reproduce all summary tables (saved to `results/tables/`) and publication figures (saved to `results/figures/`):

```bash
# Generate Table 1, Figure 1 (Ablation Boxplot), Subject Profiling Metrics, and Figure 3
poetry run python scripts/generate_ablation_figures.py \
  --results results/ablation_full.csv \
  --output-dir results

# Run Clinical Metadata Analysis (Spearman, T-Tests/ANOVA, OLS/GLM, Random Forest Importance)
poetry run python scripts/analyze_clinical_metadata.py \
  --results results/ablation_full.csv \
  --participants data/participants.csv \
  --output-dir results
```

### 5. View Experiment Metrics in MLflow UI

All runs, per-stage metrics (`Accuracy`, `Kappa`, `Sensitivity`, `Precision`, `TrainTime`, `InferTime`), and CSV artifacts are logged locally via MLflow (pass `--no-mlflow` to disable logging):

```bash
poetry run mlflow ui --port 5000
```

Then open `http://127.0.0.1:5000` in your browser.

---

## Citation

This manuscript is currently **under review**. If you use this code, methodology, or leak-free validation protocol in your research, please cite:

```bibtex
@misc{sedghi2026leakfree,
  author = {Sedghi, Amir Mahdi and Nemati, Shahla and Rohani Sarvestani, Reza},
  title  = {A Leak-Free Asymmetric Riemannian Ensemble Framework for Acute Stroke Motor Imagery {EEG} Decoding},
  year   = {2026},
  note   = {Manuscript submitted for publication},
  url    = {https://github.com/Am1rMahd1/Stroke-MI-BCI-Asymmetric-Riemannian-Ensemble}
}
```

Please also cite the original acute stroke EEG dataset:

```bibtex
@article{liu2024eeg,
  author  = {Liu, Haijie and Wei, Penghu and Wang, Haochong and Lv, Xiaodong and Duan, Wei and Li, Meijie and Zhao, Yan and Wang, Qingmei and Chen, Xinyuan and Shi, Gaige and Han, Bo and Hao, Junwei},
  title   = {An {EEG} motor imagery dataset for brain computer interface in acute stroke patients},
  journal = {Scientific Data},
  year    = {2024},
  doi     = {10.1038/s41597-023-02787-8}
}
```

---

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license. Free for academic and non-commercial research use; commercial use is prohibited without prior written permission. See [LICENSE](LICENSE) for details.
# siRNA Efficacy Prediction: Machine Learning Pipeline

Nextflow pipeline for predicting siRNA knockdown efficiency using regression and classification models.

**Paper**: Machine Learning Reveals Intrinsic Determinants of siRNA Efficacy. Christian Mandelli, Giulia Crippado  & Sathya Jali(2025)
*bioRxiv*: https://doi.org/10.1101/2025.08.11.667724
*For questions or further information, please contact Christian Mandelli.

---

[![Nextflow](https://img.shields.io/badge/nextflow-≥25.04-brightgreen.svg)](https://www.nextflow.io/)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

## Quick Start

```bash
# Clone and setup
git clone https://github.com/sathyasjali/siRNA_ML.git
cd siRNA_ML
conda env create -f environment.yml
conda activate sirna_analysis

# Run pipeline
nextflow run main.nf

# Resume from checkpoint
nextflow run main.nf -resume
```

## Train/Test Splits

Splits are automatically saved in `results/data/`:
- `train_dataset.csv` – 80% of data
- `test_dataset.csv` – 20% of data
- `train_indices.txt` / `test_indices.txt` – sample indices
- `train_test_split_summary.txt` – statistics

**Reproducible runs** (use same splits):
```bash
nextflow run main.nf -profile reproducible
```

**Customize split parameters** in `nextflow.config`:
```nextflow
params {
    test_size = 0.2      // Change split ratio
    random_seed = 42     // Change for different splits
}
```

## Models & Results

After pipeline completion:

**Trained models saved in:**
- `results/classification/` – classification models
- `results/regression/` – regression models

**Outputs:**
- `results/figures/` – publication-ready plots
- `results/tables/` – results tables
- `results/supplementary_figures/` – supplementary plots

## Make Predictions

```bash
conda activate sirna_analysis

# Classification prediction
python predict_with_saved_model.py \
  -m results/classification/classification_model_RandomForest.joblib \
  -d new_data.csv \
  -o predictions.csv

# Regression prediction
python predict_with_saved_model.py \
  -m results/regression/regression_model_XGBoost.joblib \
  -d new_data.csv \
  -o efficacy_scores.csv
```

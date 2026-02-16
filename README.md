
# Machine Learning Reveals Intrinsic Determinants of siRNA Efficacy

**Source code and data for the paper:**

> Machine Learning Reveals Intrinsic Determinants of siRNA Efficacy  
> Christian Mandelli, Giulia Crippado & Sathya Jali (2025)  
> *bioRxiv*: https://doi.org/10.1101/2025.08.11.667724

[![Nextflow](https://img.shields.io/badge/nextflow-≥25.04-brightgreen.svg)](https://www.nextflow.io/)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![run with conda](http://img.shields.io/badge/run%20with-conda-3EB049?labelColor=000000&logo=anaconda)](https://docs.conda.io/en/latest/)

---

## Overview

This repository contains the complete computational pipeline and analysis code for our study on siRNA efficacy prediction. We developed a machine learning framework that identifies sequence-based determinants of siRNA knockdown efficiency, achieving R=0.719 (R²=0.516) with Support Vector Regression.

**Key Findings:**
- Position-specific nucleotides (P1_U, P19_A) are the strongest predictors
- Composition features outperform thermodynamic features alone
- Interpretable models match deep learning performance with better transparency

## Repository Structure

```
siRNA_ML/
├── Paper/                          # Core analysis code
│   ├── data.fasta                  # Input dataset (Huesken et al., 2428 siRNAs)
│   ├── functions_enhanced.py       # Feature extraction and preprocessing
│   └── Regressor_OneHotEncoder.ipynb  # Exploratory analysis notebook
├── bin/                            # Figure and table generation scripts
│   ├── generate_table_1.py         # Main results table (Table 1)
│   ├── generate_table_sn2.py       # Ridge regression results
│   ├── generate_fig_sn2.py         # Permutation importance comparison
│   └── ...
├── modules/                        # Nextflow workflow modules
│   ├── regression.nf
│   └── classification.nf
├── main.nf                         # Main Nextflow pipeline
├── nextflow.config                 # Pipeline configuration
└── environment.yml                 # Conda environment specification
```

## Reproducing Paper Results

### Quick Reproduction

To reproduce all results from the paper:

```bash
# 1. Clone repository
git clone https://github.com/sathyasjali/siRNA_ML.git
cd siRNA_ML

# 2. Setup environment
conda env create -f environment.yml
conda activate sirna_analysis

# 3. Run complete pipeline with reproducible settings
nextflow run main.nf 

# Resume from checkpoint
nextflow run main.nf -resume

# 4. Results will be in results/ directory
```

This will generate:
- **Table 1**: Main results summary → `results/tables/table_1_results_summary.csv`
- **Figure 1**: SVR feature importance → `results/primary_figures/fig1_permutation_importance_svr_cms.png`
- **Supplementary Tables**: Table SN.2-SN.7 → `results/supplementary_tables/`
- **Supplementary Figures**: Fig SN.1-SN.3 → `results/supplementary_figures/`

### Reproducibility Details

The pipeline uses fixed random seeds (`random_state=42`) to ensure reproducible train/test splits and model training. The `-profile reproducible` flag ensures:
- Identical 80/20 train/test split
- Fixed cross-validation folds
- Deterministic permutation importance calculations

**Dataset**: We use the well-established Huesken dataset (Huesken et al., 2005) containing 2,428 siRNAs targeting 34 mRNAs.

## Pipeline Overview

### 1. Feature Extraction (190 features)

**Composition (C)**: Position-specific nucleotides (P1-P21), GC content, nucleotide frequencies  
**Motifs (M)**: Regulatory elements, palindromes, repeats, terminal motifs  
**Thermodynamic (T)**: ΔG (global, local windows), melting temperature, AU ratios  
**Structural (S)**: RNA folding energy, base-pairing density, loop topology, entropy

See **Table SN.1** in the paper for complete feature descriptions.

### 2. Regression Models

Predict continuous efficacy scores (0-1):
- **Linear Regression** (Ridge, α=5)
- **Support Vector Regression** (RBF kernel) ← Best performer
- **XGBoost** (100 trees, max_depth=4)

**Evaluation**: 5-fold cross-validation + 20% holdout test set

### 3. Classification Models

Predict binary labels at thresholds 0.5 and 0.7:
- **Logistic Regression**
- **Support Vector Machines**
- **Random Forest** (100 trees)

**Class balancing**: Undersampling to handle imbalance

### 4. Feature Analysis

Permutation importance (10 repeats) to identify:
- Most predictive features (decrease in R² for regression, ROC AUC for classification)
- Robust predictors across models
- Feature group contributions (C, M, T, S combinations)

## Key Results

### Best Models (from Table 1)

| Task | Model | Features | MAE | R² | R | ROC-AUC |
|------|-------|----------|-----|----|----|---------|
| Regression | SVR | C+M+S | 0.106 | 0.516 | **0.719** | - |
| Classification (0.5) | Logit | C+M+T | - | - | - | **0.885** |
| Classification (0.7) | SVM | C+S | - | - | - | **0.844** |

### Top Predictive Features (Figure 1)

1. **P1_U** - Uracil at position 1 (5' end)
2. **P19_A** - Adenine at position 19 (3' end)
3. **GC_Content** - Global GC percentage
4. **P1_G** - Guanine at position 1
5. **UCG%** - UCG trinucleotide frequency

These terminal nucleotides confirm known siRNA design rules about thermodynamic asymmetry.

## Usage

### Running the Full Pipeline

```bash
nextflow run main.nf
```

### Custom Analysis

Modify parameters in `nextflow.config`:

```nextflow
params {
  // Change train/test split
  test_size = 0.25              // 25% test, 75% train
  random_state = null           // Random split (not reproducible)
  
  // Adjust classification thresholds
  classification_threshold_05 = 0.5
  classification_threshold_07 = 0.6  // Custom threshold
  
  // Output location
  outdir = "results"
}
```

### Running Individual Analyses

```bash
# Only regression
nextflow run main.nf -entry regression_only

# Only classification  
nextflow run main.nf -entry classification_only

# Generate specific table
python bin/generate_table_sn2.py Paper/features.csv results/supplementary_tables .
```

## Making Predictions on New Data

Use trained models for predictions:

```bash
python predict_with_saved_model.py \
  --model results/regression/regression_model_SVR_rbf.joblib \
  --data new_sequences.csv \
  --output predictions.csv
```

Input format:
```csv
sirna_id,seq,Label
new001,UCGAAGUAUUCCGCGUACGUU,
new002,GAGCUAUGAUCCUAGACUUUU,
```

## Requirements

**Software:**
- Nextflow ≥ 25.04
- Python 3.11
- Conda

**Python packages** (see `environment.yml`):
- scikit-learn, xgboost
- pandas, numpy, matplotlib, seaborn
- ViennaRNA (RNA structure prediction)
- imbalanced-learn, joblib

**Installation:**
```bash
conda env create -f environment.yml
conda activate sirna_analysis
```

## Citation

If you use this code or data, please cite:

```bibtex
@article{mandelli2025sirna,
  title={Machine Learning Reveals Intrinsic Determinants of siRNA Efficacy},
  author={Mandelli, Christian and Crippado, Giulia and Jali, Sathya},
  journal={bioRxiv},
  year={2025},
  doi={10.1101/2025.08.11.667724}
}
```

For questions about:
- Methods and results → Contact Christian Mandelli
- Code and pipeline → Open an [issue](https://github.com/sathyasjali/siRNA_ML/issues) or contact Sathya Jali


## Acknowledgments

- Huesken et al. (2005) for the siRNA efficacy dataset
- ViennaRNA team for RNA structure prediction tools
- scikit-learn and XGBoost communities
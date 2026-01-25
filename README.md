# Machine Learning Reveals Intrinsic Determinants of siRNA Efficacy

This repository contains the source code for the analysis pipeline described in:

**Machine Learning Reveals Intrinsic Determinants of siRNA Efficacy**  
Christian Mandelli, Giulia Crippado and Sathya Jali(2025)  
*bioRxiv*: https://doi.org/10.1101/2025.08.11.667724

*For questions or further information, please contact Christian Mandelli.

---

[![Nextflow](https://img.shields.io/badge/nextflow-≥25.04-brightgreen.svg)](https://www.nextflow.io/)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

Reproducible machine learning pipeline for predicting siRNA knockdown efficiency using regression and classification models.

## Overview

This repository contains the complete analysis pipeline for siRNA efficacy prediction, implementing multiple machine learning approaches:

- **Regression Models**: SVR, XGBoost, Linear Regression
- **Classification Models**: Logistic Regression, SVM, Random Forest
- **Feature Analysis**: Importance ranking and group-based evaluation
- **Automated Outputs**: Publication-ready figures and LaTeX tables

## Requirements

- Nextflow (≥25.04)
- Conda/Miniconda
- Python 3.11
- Required packages: pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sathyasjali/siRNA_ML.git
cd siRNA_ML

conda env create -f environment.yml
conda activate sirna_analysis

# Run pipeline
nextflow run main.nf

# Resume from last checkpoint
nextflow run main.nf -resume

# View results
ls results/figures/*.png
ls results/tables/*.csv

# For regression predictions
python predict_with_saved_model.py \
  --model results/regression/regression_model_RandomForest.joblib \
  --data new_siRNA_data.csv \
  --output my_predictions.csv

# For classification predictions
python predict_with_saved_model.py \
  --model results/classification/classification_model_RandomForest.joblib \
  --data new_siRNA_data.csv \
  --output class_predictions.csv

## Using Trained Models on New Data

After running the pipeline, you can use the trained models to make predictions on new siRNA sequences.

### Available Models

Trained models are saved in `results/` directory:
- **Classification**: `results/classification/classification_model_{ModelName}.joblib`
- **Regression**: `results/regression/regression_model_{ModelName}.joblib`
- **Metadata**: Contains feature names and preprocessing info

### Quick Start

**Make predictions with the best performing model:**

```bash
conda activate sirna_analysis

# Classification (predicts high/low efficiency)
python predict_with_saved_model.py \
  --model results/classification/classification_model_RandomForest.joblib \
  --data your_new_sirnas.csv \
  --output predictions.csv

# Regression (predicts exact efficacy score)
python predict_with_saved_model.py \
  --model results/regression/regression_model_XGBoost.joblib \
  --data your_new_sirnas.csv \
  --output efficacy_scores.csv
```

### Input Data Format

Your CSV file should contain siRNA information. The script will automatically:
1. Extract features from sequences
2. Apply the same preprocessing used during training
3. Generate predictions

Minimal CSV example:
```csv
sirna_id,seq,Label
siRNA_001,AUGCAUGCAUGCAUGCAUG,0.75
siRNA_002,GCAUGCAUGCAUGCAUGCA,
```

The `Label` column is optional - include it only if you want to evaluate model performance.

### Output

**Classification output includes:**
- Predicted class (0 or 1)
- Probability for each class
- Evaluation metrics (if labels provided)

**Regression output includes:**
- Predicted efficacy score
- Evaluation metrics (R², MAE, RMSE) if labels provided

### Options

```bash
python predict_with_saved_model.py --help
```

**Arguments:**
- `--model`, `-m`: Path to trained model file (required)
- `--data`, `-d`: Path to input CSV file (required)  
- `--output`, `-o`: Output filename (default: predictions.csv)

### Example with Evaluation

If your data includes true labels, you'll get performance metrics:

```bash
python predict_with_saved_model.py \
  -m results/classification/classification_model_RandomForest.joblib \
  -d test_set.csv \
  -o rf_predictions.csv

# Output shows:
#   Accuracy:  0.8523
#   Precision: 0.8612
#   Recall:    0.8401
#   F1-Score:  0.8505
```

### Comparing Multiple Models

Test different models to find the best for your data:

```bash
# Try Logistic Regression
python predict_with_saved_model.py \
  -m results/classification/classification_model_LogisticRegression.joblib \
  -d my_data.csv -o predictions_lr.csv

# Try Random Forest  
python predict_with_saved_model.py \
  -m results/classification/classification_model_RandomForest.joblib \
  -d my_data.csv -o predictions_rf.csv

# Compare the outputs
diff predictions_lr.csv predictions_rf.csv
```

### Troubleshooting

**"Module not found: Paper.functions_enhanced"**
- Solution: Run from project root directory

**"Model file not found"**
- Solution: First run the pipeline: `nextflow run main.nf`

**"Missing features"**  
- Solution: Ensure your input CSV has all required siRNA data

For detailed usage and advanced options, see the prediction script with `--help`.
# siRNA Efficacy Prediction using Machine Learning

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
nextflow run pipeline/main.nf

# Resume from last checkpoint
nextflow run main.nf -resume

# View results
ls outputs/figures/*.png
ls outputs/tables/*.csv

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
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

# Run pipeline
nextflow run pipeline/main.nf

# View results
ls outputs/figures/*.png
ls outputs/tables/*.csv
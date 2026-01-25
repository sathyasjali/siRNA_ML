# Using Trained Models for Predictions

This guide explains how to use the trained siRNA efficacy prediction models on new datasets.

## Available Models

After running the pipeline, trained models are saved in the `results/` directory:

### Classification Models
- `results/classification/classification_model_LogisticRegression.joblib`
- `results/classification/classification_model_SVM.joblib`
- `results/classification/classification_model_RandomForest.joblib`
- `results/classification/classification_metadata.joblib` (metadata with feature information)

### Regression Models
- `results/regression/regression_metadata.joblib`
- `results/regression/regression_model_LinearRegression.joblib`
- `results/regression/regression_model_RandomForest.joblib`
- `results/regression/regression_model_Ridge.joblib`
- `results/regression/regression_model_SVR_linear.joblib`
- `results/regression/regression_model_SVR_rbf.joblib`

## Input Data Format

Your new dataset must be a CSV file with the following columns:

### Required Columns:
- **Sequence information**: Your siRNA sequences or identifiers
- **Feature columns**: The same features used during training (see metadata file)

### Optional Column:
- **Label**: Ground truth values (for evaluation). If provided, the script will calculate performance metrics.

### Example CSV Format:
```csv
sirna_id,seq,Label
siRNA_001,AUGCAUGCAUGCAUGCAUG,0.75
siRNA_002,GCAUGCAUGCAUGCAUGCA,0.82
```

## Quick Start

### 1. Prepare Your Data
Ensure your CSV file has the correct format and all required features.

### 2. Run Prediction Script

**For Classification:**
```bash
conda activate sirna_analysis
python predict_with_saved_model.py \
  --model results/classification/classification_model_RandomForest.joblib \
  --data your_new_data.csv \
  --output predictions.csv
```

**For Regression:**
```bash
conda activate sirna_analysis
python predict_with_saved_model.py \
  --model results/regression/regression_model_XGBoost.joblib \
  --data your_new_data.csv \
  --output predictions.csv
```

### 3. View Results
The output CSV will contain:

**Classification output:**
- `Predicted_Class`: Binary prediction (0 or 1)
- `Probability_Class_0`: Probability of class 0
- `Probability_Class_1`: Probability of class 1
- `True_Value`: Ground truth (if provided)

**Regression output:**
- `Predicted_Value`: Predicted efficacy score
- `True_Value`: Ground truth (if provided)

## Command Line Options

```bash
python predict_with_saved_model.py --help
```

**Arguments:**
- `--model, -m`: Path to saved model (.joblib file) [Required]
- `--data, -d`: Path to input data CSV file [Required]
- `--output, -o`: Output file for predictions (default: predictions.csv)

## Examples

### Example 1: Classification with Evaluation
If your data includes true labels, you'll get performance metrics:

```bash
python predict_with_saved_model.py \
  --model results/classification/classification_model_RandomForest.joblib \
  --data test_data_with_labels.csv \
  --output rf_predictions.csv
```

Output will show:
```
✓ Making predictions...
  Classification predictions: 1000 samples

  Evaluation Metrics:
    Accuracy:  0.8523
    Precision: 0.8612
    Recall:    0.8401
    F1-Score:  0.8505
```

### Example 2: Prediction Only (No Labels)
For new data without labels:

```bash
python predict_with_saved_model.py \
  --model results/classification/classification_model_LogisticRegression.joblib \
  --data new_sequences.csv \
  --output predictions.csv
```

### Example 3: Compare Multiple Models
Run predictions with different models and compare:

```bash
# Random Forest
python predict_with_saved_model.py \
  -m results/classification/classification_model_RandomForest.joblib \
  -d my_data.csv \
  -o predictions_rf.csv

# Logistic Regression
python predict_with_saved_model.py \
  -m results/classification/classification_model_LogisticRegression.joblib \
  -d my_data.csv \
  -o predictions_lr.csv

# SVM
python predict_with_saved_model.py \
  -m results/classification/classification_model_SVM.joblib \
  -d my_data.csv \
  -o predictions_svm.csv
```

## Data Preprocessing

The script automatically applies the same preprocessing pipeline used during training:

1. **Feature extraction** from sequences
2. **One-hot encoding** for categorical features
3. **Feature scaling** (StandardScaler for numeric features)
4. **Feature alignment** to match training data

You only need to provide raw CSV data - preprocessing is handled automatically!

## Troubleshooting

### Error: "Missing features"
**Problem:** Your input data is missing features that were used during training.

**Solution:** Ensure your CSV has all required columns. Check the metadata file:
```python
import joblib
metadata = joblib.load('results/classification/classification_metadata.joblib')
print("Required features:", metadata['feature_names'])
```

### Error: "Module not found: Paper.functions_enhanced"
**Problem:** The preprocessing module can't be found.

**Solution:** Run the script from the project root directory:
```bash
cd /path/to/siRNA_ML
python predict_with_saved_model.py --model ... --data ...
```

### Error: Model file not found
**Problem:** The model file doesn't exist.

**Solution:** 
1. Check that you've run the pipeline: `nextflow run main.nf`
2. Verify the model path: `ls -la results/classification/*.joblib`

## Using Models in Custom Python Scripts

You can also load and use models directly in your own Python code:

```python
import joblib
import pandas as pd
from Paper.functions_enhanced import PreProcessor

# Load model and metadata
model = joblib.load('results/classification/classification_model_RandomForest.joblib')
metadata = joblib.load('results/classification/classification_metadata.joblib')

# Load and preprocess your data
df = pd.read_csv('your_data.csv')
preprocessor = PreProcessor()
df_processed = preprocessor.encoder(df, 'onehot')

# Prepare features
X = df_processed.drop(['Label'], axis=1, errors='ignore')
X = X[metadata['feature_names']]  # Align features

# Make predictions
predictions = model.predict(X)
probabilities = model.predict_proba(X)  # For classification models

# Use predictions
print(f"Predictions: {predictions}")
print(f"Probabilities: {probabilities}")
```

## Model Information

To get details about a trained model:

```python
import joblib

# Load model
model = joblib.load('results/classification/classification_model_RandomForest.joblib')
metadata = joblib.load('results/classification/classification_metadata.joblib')

# Model info
print(f"Model type: {type(model).__name__}")
print(f"Number of features: {len(metadata['feature_names'])}")
print(f"Training data shape: {metadata['data_shape']}")
print(f"Class distribution: {metadata['class_distribution']}")

# For sklearn models, you can access parameters
print(f"Model parameters: {model.get_params()}")
```

## Best Practices

1. **Always use the same preprocessing**: The prediction script handles this automatically
2. **Check metadata**: Verify your data has all required features before prediction
3. **Validate predictions**: If possible, include ground truth labels to assess performance
4. **Compare models**: Try multiple models and select the best for your use case
5. **Save results**: Always save predictions to CSV for reproducibility

## Support

For issues or questions:
1. Check that your conda environment is activated: `conda activate sirna_analysis`
2. Verify all dependencies are installed: `conda list`
3. Review error messages carefully - they indicate what's missing
4. Check the pipeline ran successfully: `ls -la results/classification/`
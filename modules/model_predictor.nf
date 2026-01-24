process PREDICT_WITH_SAVED_MODEL {
    publishDir "${params.outdir}/predictions", mode: 'copy'
    
    input:
    path model_file
    path data_csv
    
    output:
    path "predictions_*.csv"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    python3 <<'PYEOF'
import joblib
import pandas as pd
import sys
sys.path.insert(0, '$projectDir')
from Paper.functions_enhanced import PreProcessor

# Load the saved model
model = joblib.load('$model_file')
print(f'Loaded model from: $model_file')
print(f'Model type: {type(model).__name__}')

# Load and preprocess new data
df = pd.read_csv('$data_csv')
preprocessor = PreProcessor()
df = preprocessor.encoder(df, 'onehot')

X = df.drop(['Label'], axis=1) if 'Label' in df.columns else df

# Make predictions
predictions = model.predict(X)

# Save predictions
results = pd.DataFrame({
    'Predicted_Label': predictions
})

# If it's a classifier with probability support, add probabilities
if hasattr(model, 'predict_proba'):
    proba = model.predict_proba(X)
    results['Probability_Class_0'] = proba[:, 0]
    results['Probability_Class_1'] = proba[:, 1]

model_name = '$model_file'.replace('.joblib', '').replace('regression_model_', '').replace('classification_model_', '')
results.to_csv(f'predictions_{model_name}.csv', index=False)
print(f'Predictions saved to: predictions_{model_name}.csv')
print(f'Number of predictions: {len(predictions)}')
PYEOF
    """
}
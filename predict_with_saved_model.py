#!/usr/bin/env python3
"""
Utility script to make predictions using saved models from the siRNA ML pipeline.

Usage:
    python predict_with_saved_model.py --model outputs/regression/regression_model_RandomForest.joblib --data new_data.csv
"""

import joblib
import pandas as pd
import argparse
import sys
from pathlib import Path

# Add Paper directory to path for preprocessing functions
sys.path.insert(0, str(Path(__file__).parent))
from Paper.functions_enhanced import PreProcessor


def load_model_and_metadata(model_path):
    """Load the trained model and its metadata."""
    model = joblib.load(model_path)
    print(f"✓ Loaded model: {model_path}")
    print(f"  Model type: {type(model).__name__}")
    
    # Try to load metadata from the same directory
    model_dir = Path(model_path).parent
    metadata_file = model_dir / f"{Path(model_path).stem.split('_model_')[0]}_metadata.joblib"
    
    metadata = None
    if metadata_file.exists():
        metadata = joblib.load(metadata_file)
        print(f"✓ Loaded metadata: {metadata_file}")
        print(f"  Expected features: {len(metadata['feature_names'])}")
    else:
        print(f"⚠ Metadata not found at: {metadata_file}")
    
    return model, metadata


def prepare_data(data_path, metadata=None):
    """Load and preprocess data for prediction."""
    print(f"\n✓ Loading data: {data_path}")
    df = pd.read_csv(data_path)
    print(f"  Original shape: {df.shape}")
    
    # Preprocess the data
    preprocessor = PreProcessor()
    df_processed = preprocessor.encoder(df, 'onehot')
    print(f"  Processed shape: {df_processed.shape}")
    
    # Separate features from label if it exists
    has_label = 'Label' in df_processed.columns
    if has_label:
        X = df_processed.drop(['Label'], axis=1)
        y_true = df_processed['Label']
        print(f"  Found ground truth labels")
    else:
        X = df_processed
        y_true = None
        print(f"  No labels found (prediction only)")
    
    # Validate features if metadata is available
    if metadata:
        expected_features = metadata['feature_names']
        missing_features = set(expected_features) - set(X.columns)
        extra_features = set(X.columns) - set(expected_features)
        
        if missing_features:
            print(f"⚠ Missing features: {missing_features}")
        if extra_features:
            print(f"⚠ Extra features: {extra_features}")
        
        # Reorder columns to match training data
        X = X[expected_features]
    
    return X, y_true


def make_predictions(model, X, y_true=None):
    """Make predictions and optionally evaluate against ground truth."""
    print(f"\n✓ Making predictions...")
    predictions = model.predict(X)
    
    results = pd.DataFrame({
        'Predicted_Value': predictions
    })
    
    # Add probabilities for classification models
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X)
        results['Probability_Class_0'] = proba[:, 0]
        results['Probability_Class_1'] = proba[:, 1]
        results['Predicted_Class'] = predictions
        print(f"  Classification predictions: {len(predictions)} samples")
    else:
        print(f"  Regression predictions: {len(predictions)} samples")
    
    # Evaluate if ground truth is available
    if y_true is not None:
        results['True_Value'] = y_true.values
        
        if hasattr(model, 'predict_proba'):
            # Classification metrics
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            acc = accuracy_score(y_true, predictions)
            prec = precision_score(y_true, predictions, average='binary')
            rec = recall_score(y_true, predictions, average='binary')
            f1 = f1_score(y_true, predictions, average='binary')
            
            print(f"\n  Evaluation Metrics:")
            print(f"    Accuracy:  {acc:.4f}")
            print(f"    Precision: {prec:.4f}")
            print(f"    Recall:    {rec:.4f}")
            print(f"    F1-Score:  {f1:.4f}")
        else:
            # Regression metrics
            from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
            import numpy as np
            r2 = r2_score(y_true, predictions)
            mae = mean_absolute_error(y_true, predictions)
            rmse = np.sqrt(mean_squared_error(y_true, predictions))
            
            print(f"\n  Evaluation Metrics:")
            print(f"    R² Score: {r2:.4f}")
            print(f"    MAE:      {mae:.4f}")
            print(f"    RMSE:     {rmse:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Make predictions using saved siRNA ML models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Regression prediction
  python predict_with_saved_model.py \\
    --model outputs/regression/regression_model_RandomForest.joblib \\
    --data new_data.csv \\
    --output predictions.csv
  
  # Classification prediction
  python predict_with_saved_model.py \\
    --model outputs/classification/classification_model_RandomForest.joblib \\
    --data new_data.csv \\
    --output class_predictions.csv
        """
    )
    
    parser.add_argument('--model', '-m', required=True,
                       help='Path to saved model (.joblib file)')
    parser.add_argument('--data', '-d', required=True,
                       help='Path to input data CSV file')
    parser.add_argument('--output', '-o', default='predictions.csv',
                       help='Output file for predictions (default: predictions.csv)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not Path(args.model).exists():
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)
    
    if not Path(args.data).exists():
        print(f"Error: Data file not found: {args.data}")
        sys.exit(1)
    
    print("=" * 60)
    print("siRNA ML Model Predictor")
    print("=" * 60)
    
    # Load model
    model, metadata = load_model_and_metadata(args.model)
    
    # Prepare data
    X, y_true = prepare_data(args.data, metadata)
    
    # Make predictions
    results = make_predictions(model, X, y_true)
    
    # Save results
    results.to_csv(args.output, index=False)
    print(f"\n✓ Predictions saved to: {args.output}")
    print(f"  Total predictions: {len(results)}")
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
import sys
from scipy.stats import pearsonr
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from itertools import combinations
import scipy.stats
import re

def calculate_metrics(y_true, y_pred):
    """Calculate regression metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    r = scipy.stats.pearsonr(y_true, y_pred)[0]
    return mae, rmse, r2, r

from sklearn.model_selection import cross_validate, KFold
from scipy.stats import pearsonr

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train Ridge regression with CV and return metrics matching notebook"""
    numeric_continuous_cols = X_train.select_dtypes(exclude=["bool"]).columns.tolist()
    onehot_cols = X_train.select_dtypes(include=["bool"]).columns.tolist()
    
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_continuous_cols),
        ("onehot", "passthrough", onehot_cols)
    ])
    
    pipeline = Pipeline([
        ("preproc", preprocessor),
        ("linreg", Ridge(alpha=5.0))  # No random_state
    ])
    
    # Cross-validation on training set
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=kf,
        scoring=['neg_mean_absolute_error', 'neg_root_mean_squared_error', 'r2'],
        return_train_score=True
    )
    
    # Train metrics from CV mean
    train_mae = -scores['train_neg_mean_absolute_error'].mean()
    train_rmse = -scores['train_neg_root_mean_squared_error'].mean()
    train_r2 = scores['train_r2'].mean()
    train_r = np.sqrt(train_r2)  # Match notebook: sqrt(R²)
    
    # Fit on full training set for test evaluation
    pipeline.fit(X_train, y_train)
    y_test_pred = pipeline.predict(X_test)
    
    # Test metrics
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_r2 = r2_score(y_test, y_test_pred)
    test_r = pearsonr(y_test, y_test_pred)[0]
    
    return (train_mae, train_rmse, train_r2, train_r), (test_mae, test_rmse, test_r2, test_r)

def create_regression_table(csv_path, project_dir):
    """Generate Table SN.2: Linear Regression Performance"""
    sys.path.insert(0, project_dir)
    from Paper.functions_enhanced import FeaturesExtractor, PreProcessor
    
    print("Loading and preprocessing data...")
    df = pd.read_csv(csv_path)
    df.drop(columns=["five_prime_seq","three_prime_seq","dg_1_4","dg_5_8","dg_13_14","dg_18_19","pos1_U","pos19_A"], 
            inplace=True, errors="ignore")
    
    processor = PreProcessor()
    features_df = processor.preprocess(df)
    dfle = processor.encoder(features_df, "onehot", primes=False)
    
    extractor = FeaturesExtractor(f"{project_dir}/Paper/data.fasta")
    feature_categories = extractor.generate_feature_categories(dfle)
    
    X = dfle.drop(columns=["Label"])
    y = dfle["Label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    results = []
    
    print("Testing feature combinations...")
    # Test all combinations
    for r in range(1, len(feature_categories) + 1):
        for combo in combinations(feature_categories.keys(), r):
            combo_abbrev = " + ".join(combo)  # Keys are already abbreviated: 'C', 'M', 'T', 'S'
            
            feature_subset = []
            for group in combo:
                feature_subset += feature_categories[group]
            
            X_train_subset = X_train[feature_subset]
            X_test_subset = X_test[feature_subset]
            
            train_metrics, test_metrics = train_and_evaluate(X_train_subset, X_test_subset, y_train, y_test)
            
            results.append({
                'Feature Group': combo_abbrev,
                'Train_MAE': train_metrics[0],
                'Train_RMSE': train_metrics[1],
                'Train_R2': train_metrics[2],
                'Train_R': train_metrics[3],
                'Test_MAE': test_metrics[0],
                'Test_RMSE': test_metrics[1],
                'Test_R2': test_metrics[2],
                'Test_R': test_metrics[3]
            })
    
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('Test_R', ascending=False)
    
    return df_results

def save_as_csv(df, output_path):
    """Save table as CSV with formatted decimals"""
    df_formatted = df.copy()
    
    # Format numeric columns to 3 decimal places
    numeric_cols = ['Train_MAE', 'Train_RMSE', 'Train_R2', 'Train_R', 
                    'Test_MAE', 'Test_RMSE', 'Test_R2', 'Test_R']
    for col in numeric_cols:
        df_formatted[col] = df_formatted[col].apply(lambda x: f"{x:.3f}")
    
    df_formatted.to_csv(output_path, index=False)
    print(f"Saved CSV: {output_path}")

def save_as_latex(df, output_path):
    """Generate LaTeX table matching the published style (bold best test values, etc.)"""
    # Find the best row (first after sorting by Test_R)
    best_idx = 0  # assuming df is already sorted descending by Test_R

    latex_str = r"""\begin{table}[h]
\centering
\caption{Linear Regression Performance. Models trained on different feature group combinations, sorted by $R$ Pearson coefficient. Best test $R^2$ and $R$ values are highlighted. C: Composition features; M: Motif and regulatory elements; T: Thermodynamic stability features; S: Structural complexity features.\protect\footnote{Corrected in revision: Original RMSE values were reported as MSE due to an omitted square root in calculation. Corrected RMSE values are ≈0.144 for top models, consistent with the normalized efficacy scale (0–1) and main SVR results.}}
\label{tab:sn2}
\begin{tabular}{l|rrrr|rrrr}
\hline
 & \multicolumn{4}{c|}{Train} & \multicolumn{4}{c}{Test} \\
Feature Group & MAE & RMSE & $R^2$ & $R$ & MAE & RMSE & $R^2$ & $R$ \\
\hline
"""

    for idx, row in df.iterrows():
        # Bold best test values only on the top row
        if idx == best_idx:
            mae_test   = f"\\textbf{{{row['Test_MAE']:.3f}}}"
            rmse_test  = f"\\textbf{{{row['Test_RMSE']:.3f}}}"
            r2_test    = f"\\textbf{{{row['Test_R2']:.3f}}}"
            r_test     = f"\\textbf{{{row['Test_R']:.3f}}}"
        else:
            mae_test   = f"{row['Test_MAE']:.3f}"
            rmse_test  = f"{row['Test_RMSE']:.3f}"
            r2_test    = f"{row['Test_R2']:.3f}"
            r_test     = f"{row['Test_R']:.3f}"

        row_str = (
            f"{row['Feature Group']} & "
            f"{row['Train_MAE']:.3f} & {row['Train_RMSE']:.3f} & {row['Train_R2']:.3f} & {row['Train_R']:.3f} & "
            f"{mae_test} & {rmse_test} & {r2_test} & {r_test} \\\\\n"
        )
        latex_str += row_str

    latex_str += r"""\hline
\end{tabular}
\end{table}
"""

    with open(output_path, 'w') as f:
        f.write(latex_str)
    print(f"Saved LaTeX: {output_path}")
def main(csv_path, output_dir, project_dir):
    """Generate Table SN.2 in multiple formats"""
    print("Generating Table SN.2...")
    
    df = create_regression_table(csv_path, project_dir)
    
    # Save as CSV
    csv_path = f"{output_dir}/table_sn2_regression_performance.csv"
    save_as_csv(df, csv_path)
    
    # Save as LaTeX
    latex_path = f"{output_dir}/table_sn2_regression_performance.tex"
    save_as_latex(df, latex_path)
    
    print(f"\nTable SN.2 Summary:")
    print(f"  Total combinations: {len(df)}")
    print(f"  Best combination: {df.iloc[0]['Feature Group']}")
    print(f"  Best Test R: {df.iloc[0]['Test_R']:.3f}")
    print(f"  Best Test R²: {df.iloc[0]['Test_R2']:.3f}")
    
    print(f"\nGenerated Table SN.2:")
    print(f"  - {csv_path}")
    print(f"  - {latex_path}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python generate_table_sn2.py <csv_path> <output_dir> <project_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
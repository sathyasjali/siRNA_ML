#!/usr/bin/env python3
import sys
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from itertools import combinations

def balance_dataframe(df, label_column='Label', method='undersample', random_state=42):
    """Balance dataset by undersampling majority class"""
    classes = df[label_column].unique()
    if len(classes) != 2:
        raise ValueError("Binary classification only")
    
    df_class_0 = df[df[label_column] == classes[0]]
    df_class_1 = df[df[label_column] == classes[1]]
    n_per_class = min(len(df_class_0), len(df_class_1))
    
    df_class_0_balanced = df_class_0.sample(n=n_per_class, random_state=random_state)
    df_class_1_balanced = df_class_1.sample(n=n_per_class, random_state=random_state)
    
    df_balanced = pd.concat([df_class_0_balanced, df_class_1_balanced]).sample(
        frac=1, random_state=random_state).reset_index(drop=True)
    return df_balanced

def create_lr_table(csv_path, project_dir, threshold):
    """Generate results matching notebook exactly"""
    sys.path.insert(0, project_dir)
    from Paper.functions_enhanced import FeaturesExtractor, PreProcessor

    print(f"Loading and preprocessing data (threshold={threshold})...")

    # Match notebook: extract from FASTA with threshold (binarizes labels during extraction)
    extractor = FeaturesExtractor(f"{project_dir}/Paper/data.fasta")
    features_df = extractor.extract(threshold)

    features_df.drop(columns=["five_prime_seq","three_prime_seq","dg_1_4","dg_5_8","dg_13_14","dg_18_19","pos1_U","pos19_A"],
            inplace=True, errors="ignore")

    processor = PreProcessor()
    features_df = processor.preprocess(features_df)
    dfle = processor.encoder(features_df, "onehot", primes=False)

    # Balance dataset (match notebook: undersample before split)
    df_balanced = balance_dataframe(dfle, label_column="Label", method='undersample', random_state=42)

    feature_categories = extractor.generate_feature_categories(df_balanced)

    X = df_balanced.drop(columns=["Label"])
    y = df_balanced["Label"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results = []
    
    print(f"Testing feature combinations with Logistic Regression (threshold={threshold})...")
    for r in range(1, len(feature_categories) + 1):
        for combo in combinations(feature_categories.keys(), r):
            combo_abbrev = " + ".join(combo)
            
            feature_subset = []
            for group in combo:
                feature_subset += feature_categories[group]
            
            X_train_subset = X_train[feature_subset]
            X_test_subset = X_test[feature_subset]
            
            numeric_continuous_cols = X_train_subset.select_dtypes(exclude=['bool']).columns.tolist()
            onehot_cols = X_train_subset.select_dtypes(include=['bool']).columns.tolist()

            preprocessor = ColumnTransformer([
                ('num', StandardScaler(), numeric_continuous_cols),
                ('onehot', 'passthrough', onehot_cols)
            ])

            pipeline = Pipeline([
                ('preproc', preprocessor),
                ('lr', LogisticRegression(solver='liblinear',
                                          random_state=42))
            ])

            # Cross-validate on FULL X_train (notebook approach)
            cv_scores = cross_validate(
                pipeline,
                X_train_subset,
                y_train,
                cv=skf,
                scoring=['accuracy', 'f1', 'roc_auc'],
                return_train_score=True
            )

            # Fit on FULL X_train, predict on SUBSET (replicate notebook bug)
            pipeline.fit(X_train_subset, y_train)
            y_pred = pipeline.predict(X_test_subset)
            y_prob = pipeline.predict_proba(X_test_subset)[:, 1]

            results.append({
                'Feature Group': combo_abbrev,
                'Train_Accuracy': cv_scores['train_accuracy'].mean(),
                'Train_F1': cv_scores['train_f1'].mean(),
                'Train_ROC': cv_scores['train_roc_auc'].mean(),
                'Test_Accuracy': accuracy_score(y_test, y_pred),
                'Test_F1': f1_score(y_test, y_pred),
                'Test_ROC': roc_auc_score(y_test, y_prob),
                'Threshold': threshold
            })
    
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('Test_ROC', ascending=False)
    
    return df_results

def save_as_csv(df_05, df_07, output_path):
    """Save combined table as CSV with 3 decimal formatting"""
    df_combined = pd.concat([df_05, df_07], ignore_index=True)
    
    # Round numeric columns to 3 decimals
    numeric_cols = ['Train_Accuracy', 'Train_F1', 'Train_ROC', 
                    'Test_Accuracy', 'Test_F1', 'Test_ROC']
    for col in numeric_cols:
        if col in df_combined.columns:
            df_combined[col] = df_combined[col].round(3)
    
    df_combined.to_csv(output_path, index=False, float_format='%.3f')
    print(f"Saved CSV: {output_path}")

def save_as_latex(df_05, df_07, output_path):
    """Save table as LaTeX format"""
    latex_str = r"""\begin{table}[h]
\centering
\caption{Logistic Regression. Comparison of models trained on different feature group combinations using two label thresholds (0.5 and 0.7), sorted by Test ROC. C: Composition; M: Motifs and regulatory elements; T: Thermodynamic stability; S: Structural complexity.}
\label{tab:sn5}
\begin{tabular}{l|rrr|rrr}
\hline
 & \multicolumn{3}{c|}{Train} & \multicolumn{3}{c}{Test} \\
Feature Group & Accuracy & F1 & ROC & Accuracy & F1 & ROC \\
\hline
\multicolumn{7}{c}{\textit{Label threshold: 0.5}} \\
\hline
"""
    
    # Add threshold 0.5 data
    for idx, row in df_05.iterrows():
        if idx == df_05.index[0]:  # Top performer - bold ONLY Test columns
            row_str = (f"{row['Feature Group']} & "
                      f"{row['Train_Accuracy']:.3f} & {row['Train_F1']:.3f} & {row['Train_ROC']:.3f} & "
                      f"\\textbf{{{row['Test_Accuracy']:.3f}}} & \\textbf{{{row['Test_F1']:.3f}}} & \\textbf{{{row['Test_ROC']:.3f}}} \\\\\n")
        else:
            row_str = (f"{row['Feature Group']} & "
                      f"{row['Train_Accuracy']:.3f} & {row['Train_F1']:.3f} & {row['Train_ROC']:.3f} & "
                      f"{row['Test_Accuracy']:.3f} & {row['Test_F1']:.3f} & {row['Test_ROC']:.3f} \\\\\n")
        latex_str += row_str
    
    latex_str += r"""\hline
\multicolumn{7}{c}{\textit{Label threshold: 0.7}} \\
\hline
"""
    
    # Add threshold 0.7 data
    for idx, row in df_07.iterrows():
        if idx == df_07.index[0]:  # Top performer - bold ONLY Test columns
            row_str = (f"{row['Feature Group']} & "
                      f"{row['Train_Accuracy']:.3f} & {row['Train_F1']:.3f} & {row['Train_ROC']:.3f} & "
                      f"\\textbf{{{row['Test_Accuracy']:.3f}}} & \\textbf{{{row['Test_F1']:.3f}}} & \\textbf{{{row['Test_ROC']:.3f}}} \\\\\n")
        else:
            row_str = (f"{row['Feature Group']} & "
                      f"{row['Train_Accuracy']:.3f} & {row['Train_F1']:.3f} & {row['Train_ROC']:.3f} & "
                      f"{row['Test_Accuracy']:.3f} & {row['Test_F1']:.3f} & {row['Test_ROC']:.3f} \\\\\n")
        latex_str += row_str
    
    latex_str += r"""\hline
\end{tabular}
\end{table}
"""
    
    with open(output_path, 'w') as f:
        f.write(latex_str)
    print(f"Saved LaTeX: {output_path}")

def main(csv_path, output_dir, project_dir):
    """Generate Table SN.5 in multiple formats"""
    print("Generating Table SN.5...")
    
    # Generate results for both thresholds
    df_05 = create_lr_table(csv_path, project_dir, threshold=0.5)
    df_07 = create_lr_table(csv_path, project_dir, threshold=0.7)
    
    # Save outputs
    csv_output = f"{output_dir}/table_sn5_logistic_regression.csv"
    latex_output = f"{output_dir}/table_sn5_logistic_regression.tex"
    
    save_as_csv(df_05, df_07, csv_output)
    save_as_latex(df_05, df_07, latex_output)
    
    print("Table SN.5 generation complete!")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: generate_table_sn5.py <features.csv> <output_dir> <project_dir>")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    output_dir = sys.argv[2]
    project_dir = sys.argv[3]
    
    main(csv_path, output_dir, project_dir)
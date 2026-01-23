#!/usr/bin/env python3
import sys
import pandas as pd

def create_table_1():
    """Create Table 1: Main results summary from supplementary tables"""
    
    sn2 = pd.read_csv("supplementary_tables/table_sn2_regression_performance.csv")
    sn3 = pd.read_csv("supplementary_tables/table_sn3_svr_performance.csv")
    sn4 = pd.read_csv("supplementary_tables/table_sn4_xgboost_performance.csv")
    sn5 = pd.read_csv("supplementary_tables/table_sn5_logistic_regression.csv")
    sn6 = pd.read_csv("supplementary_tables/table_sn6_svm.csv")
    sn7 = pd.read_csv("supplementary_tables/table_sn7_random_forest.csv")
    
    results = []
    
    # ============= REGRESSION SECTION =============
    # Best SVR models (top 3 by R)
    svr_top = sn3.nlargest(3, 'Test_R')[['Feature Group', 'Test_MAE', 'Test_R2', 'Test_R']]
    for _, row in svr_top.iterrows():
        results.append({
            'Task': 'Regression',
            'Model': 'SVR',
            'Feature Set': row['Feature Group'].replace(' ', ''),
            'MAE': row['Test_MAE'],
            'R2': row['Test_R2'],
            'R': row['Test_R']
        })
    
    # Best XGBoost model
    xgb_top = sn4.nlargest(1, 'Test_R')[['Feature Group', 'Test_MAE', 'Test_R2', 'Test_R']].iloc[0]
    results.append({
        'Task': 'Regression',
        'Model': 'XGBoost',
        'Feature Set': xgb_top['Feature Group'].replace(' ', ''),
        'MAE': xgb_top['Test_MAE'],
        'R2': xgb_top['Test_R2'],
        'R': xgb_top['Test_R']
    })
    
    # Best LR model
    lr_top = sn2.nlargest(1, 'Test_R')[['Feature Group', 'Test_MAE', 'Test_R2', 'Test_R']].iloc[0]
    results.append({
        'Task': 'Regression',
        'Model': 'LR',
        'Feature Set': lr_top['Feature Group'].replace(' ', ''),
        'MAE': lr_top['Test_MAE'],
        'R2': lr_top['Test_R2'],
        'R': lr_top['Test_R']
    })
    
    # ============= CLASSIFICATION THRESHOLD 0.5 =============
    # Best Logistic Regression models (top 3)
    logit_05 = sn5[sn5['Threshold'] == 0.5].nlargest(3, 'Test_ROC')[['Feature Group', 'Test_Accuracy', 'Test_F1', 'Test_ROC']]
    for _, row in logit_05.iterrows():
        results.append({
            'Task': 'Classification\nLabel threshold: 0.5',
            'Model': 'Logit',
            'Feature Set': row['Feature Group'].replace(' ', ''),
            'Accuracy': row['Test_Accuracy'],
            'F1': row['Test_F1'],
            'ROC': row['Test_ROC']
        })
    
    # Best RF model (threshold 0.5)
    rf_05 = sn7[sn7['Threshold'] == 0.5].nlargest(1, 'Test_ROC')[['Feature Group', 'Test_Accuracy', 'Test_F1', 'Test_ROC']].iloc[0]
    results.append({
        'Task': 'Classification\nLabel threshold: 0.5',
        'Model': 'RF',
        'Feature Set': rf_05['Feature Group'].replace(' ', ''),
        'Accuracy': rf_05['Test_Accuracy'],
        'F1': rf_05['Test_F1'],
        'ROC': rf_05['Test_ROC']
    })
    
    # Best SVM model (threshold 0.5)
    svm_05 = sn6[sn6['Threshold'] == 0.5].nlargest(1, 'Test_ROC')[['Feature Group', 'Test_Accuracy', 'Test_F1', 'Test_ROC']].iloc[0]
    results.append({
        'Task': 'Classification\nLabel threshold: 0.5',
        'Model': 'SVM',
        'Feature Set': svm_05['Feature Group'].replace(' ', ''),
        'Accuracy': svm_05['Test_Accuracy'],
        'F1': svm_05['Test_F1'],
        'ROC': svm_05['Test_ROC']
    })
    
    # ============= CLASSIFICATION THRESHOLD 0.7 =============
    # Best SVM models (top 3)
    svm_07 = sn6[sn6['Threshold'] == 0.7].nlargest(3, 'Test_ROC')[['Feature Group', 'Test_Accuracy', 'Test_F1', 'Test_ROC']]
    for _, row in svm_07.iterrows():
        results.append({
            'Task': 'Classification\nLabel threshold: 0.7',
            'Model': 'SVM',
            'Feature Set': row['Feature Group'].replace(' ', ''),
            'Accuracy': row['Test_Accuracy'],
            'F1': row['Test_F1'],
            'ROC': row['Test_ROC']
        })
    
    # Best Logit model (threshold 0.7)
    logit_07 = sn5[sn5['Threshold'] == 0.7].nlargest(1, 'Test_ROC')[['Feature Group', 'Test_Accuracy', 'Test_F1', 'Test_ROC']].iloc[0]
    results.append({
        'Task': 'Classification\nLabel threshold: 0.7',
        'Model': 'Logit',
        'Feature Set': logit_07['Feature Group'].replace(' ', ''),
        'Accuracy': logit_07['Test_Accuracy'],
        'F1': logit_07['Test_F1'],
        'ROC': logit_07['Test_ROC']
    })
    
    # Best RF model (threshold 0.7)
    rf_07 = sn7[sn7['Threshold'] == 0.7].nlargest(1, 'Test_ROC')[['Feature Group', 'Test_Accuracy', 'Test_F1', 'Test_ROC']].iloc[0]
    results.append({
        'Task': 'Classification\nLabel threshold: 0.7',
        'Model': 'RF',
        'Feature Set': rf_07['Feature Group'].replace(' ', ''),
        'Accuracy': rf_07['Test_Accuracy'],
        'F1': rf_07['Test_F1'],
        'ROC': rf_07['Test_ROC']
    })
    
    return pd.DataFrame(results)

def save_as_csv(df, output_path):
    """Save table as CSV"""
    df.to_csv(output_path, index=False)
    print(f"Saved CSV: {output_path}")

def save_as_latex(df, output_path):
    """Save table as LaTeX"""
    latex_str = r"""\begin{table}[h]
\centering
\caption{Results summary (test set performance). Models trained on different feature group combinations, sorted by $R$ Pearson coefficient. Best test $R^2$ and $R$ values are highlighted. C: Composition features; M: Motif and regulatory elements; T: Thermodynamic stability features; S: Structural complexity features.}
\label{tab:1}
\begin{tabular}{lllrrr}
\hline
Task & Model & Feature Set & MAE & $R^2$ & $R$ \\
\hline
"""
    
    # Add regression section
    for idx, row in df[df['Task'] == 'Regression'].iterrows():
        if idx == 0:
            latex_str += (f"{row['Task']} & {row['Model']} & {row['Feature Set']} & "
                         f"{row['MAE']:.3f} & \\textbf{{{row['R2']:.3f}}} & \\textbf{{{row['R']:.3f}}} \\\\\n")
        else:
            latex_str += (f" & {row['Model']} & {row['Feature Set']} & "
                         f"{row['MAE']:.3f} & {row['R2']:.3f} & {row['R']:.3f} \\\\\n")
    
    latex_str += r"""\hline
Task & Model & Feature Set & Accuracy & F1 & ROC \\
\hline
"""
    
    # Add classification threshold 0.5
    task_05 = 'Classification\nLabel threshold: 0.5'
    first_05 = True
    for idx, row in df[df['Task'] == task_05].iterrows():
        if first_05:
            latex_str += (f"Classification & {row['Model']} & {row['Feature Set']} & "
                         f"{row['Accuracy']:.3f} & {row['F1']:.3f} & {row['ROC']:.3f} \\\\\n")
            latex_str += r"\textit{Label threshold: 0.5}"
            latex_str += f" & {row['Model']} & {row['Feature Set']} & {row['Accuracy']:.3f} & {row['F1']:.3f} & {row['ROC']:.3f} \\\\\n"
            first_05 = False
        else:
            latex_str += (f" & {row['Model']} & {row['Feature Set']} & "
                         f"{row['Accuracy']:.3f} & {row['F1']:.3f} & {row['ROC']:.3f} \\\\\n")
    
    # Add classification threshold 0.7
    task_07 = 'Classification\nLabel threshold: 0.7'
    first_07 = True
    for idx, row in df[df['Task'] == task_07].iterrows():
        if first_07:
            latex_str += r"\hline" + "\n"
            latex_str += r"Classification & " + f"{row['Model']} & {row['Feature Set']} & {row['Accuracy']:.3f} & {row['F1']:.3f} & {row['ROC']:.3f} \\\\\n"
            latex_str += r"\textit{Label threshold: 0.7}"
            latex_str += f" & {row['Model']} & {row['Feature Set']} & {row['Accuracy']:.3f} & {row['F1']:.3f} & {row['ROC']:.3f} \\\\\n"
            first_07 = False
        else:
            latex_str += (f" & {row['Model']} & {row['Feature Set']} & "
                         f"{row['Accuracy']:.3f} & {row['F1']:.3f} & {row['ROC']:.3f} \\\\\n")
    
    latex_str += r"""\hline
\end{tabular}
\end{table}
"""
    
    with open(output_path, 'w') as f:
        f.write(latex_str)
    print(f"Saved LaTeX: {output_path}")

def main():
    """Generate Table 1"""
    print("Generating Table 1...")
    
    df = create_table_1()
    
    save_as_csv(df, "table_1_results_summary.csv")
    save_as_latex(df, "table_1_results_summary.tex")
    
    print("Table 1 generation complete!")

if __name__ == "__main__":
    main()
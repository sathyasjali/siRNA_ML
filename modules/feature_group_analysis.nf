process FEATURE_GROUP_ANALYSIS {
    publishDir "${params.outdir}/tables", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "*.csv"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    python3 <<'PYEOF'
import sys
sys.path.insert(0, '$projectDir')
from Paper.functions_enhanced import PreProcessor
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import make_scorer, r2_score, mean_absolute_error, mean_squared_error
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('$csv')
preprocessor = PreProcessor()
df = preprocessor.encoder(df, 'onehot')

# Define feature groups
thermodynamics = ['Global_ΔG', 'Global_Tm', 'RNAfold_MFE', 'RNAfold_Tm']
structure = ['Shannon_Entropy', 'Palindrome_Count', 'Max_Palindrome_Length']
position_cols = [c for c in df.columns if c.startswith('P') and c != 'Palindrome_Count']
sequence = [c for c in df.columns if c.endswith('_A') or c.endswith('_C') or c.endswith('_G') or c.endswith('_U')]

thermodynamics = [c for c in thermodynamics if c in df.columns]
structure = [c for c in structure if c in df.columns]
position_cols = [c for c in position_cols if c in df.columns]
sequence = [c for c in sequence if c in df.columns]

feature_groups = {
    'Thermodynamics': thermodynamics,
    'Structure': structure,
    'Position': position_cols,
    'Sequence': sequence
}

# Generate all combinations
all_combinations = []
for r in range(1, 5):
    for combo in combinations(feature_groups.keys(), r):
        features = []
        for group in combo:
            features.extend(feature_groups[group])
        all_combinations.append(('+'.join(combo), features))

X = df.drop(['Label'], axis=1)
y = df['Label']

# REGRESSION ANALYSIS
print("="*80)
print("REGRESSION FEATURE GROUP ANALYSIS")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_temp, X_val, y_train_temp, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

reg_models = {
    'LinearRegression': Ridge(alpha=0),
    'Ridge': Ridge(alpha=5),
    'SVR': SVR(kernel='linear', C=0.2),
    'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2)
}

for model_name, model in reg_models.items():
    results = []
    for group_name, features in all_combinations:
        try:
            X_sub_train = X_train_temp[features]
            X_sub_val = X_val[features]
            X_sub_test = X_test[features]
            
            model_clone = model.__class__(**model.get_params())
            model_clone.fit(X_sub_train, y_train_temp)
            
            # Train metrics
            y_pred_train = model_clone.predict(X_sub_train)
            mae_train = mean_absolute_error(y_train_temp, y_pred_train)
            rmse_train = np.sqrt(mean_squared_error(y_train_temp, y_pred_train))
            r2_train = r2_score(y_train_temp, y_pred_train)
            r_train = np.corrcoef(y_train_temp, y_pred_train)[0, 1]
            
            # Val metrics
            y_pred_val = model_clone.predict(X_sub_val)
            mae_val = mean_absolute_error(y_val, y_pred_val)
            rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val))
            r2_val = r2_score(y_val, y_pred_val)
            r_val = np.corrcoef(y_val, y_pred_val)[0, 1]
            
            # Test metrics
            y_pred_test = model_clone.predict(X_sub_test)
            mae_test = mean_absolute_error(y_test, y_pred_test)
            rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
            r2_test = r2_score(y_test, y_pred_test)
            r_test = np.corrcoef(y_test, y_pred_test)[0, 1]
            
            results.append({
                'Feature_Group': group_name,
                'MAE_train': mae_train, 'RMSE_train': rmse_train, 'R2_train': r2_train, 'R_train': r_train,
                'MAE_val': mae_val, 'RMSE_val': rmse_val, 'R2_val': r2_val, 'R_val': r_val,
                'MAE_test': mae_test, 'RMSE_test': rmse_test, 'R2_test': r2_test, 'R_test': r_test
            })
        except Exception as e:
            print(f"Error with {group_name}: {e}")
            continue
    
    results_df = pd.DataFrame(results).sort_values('R_test', ascending=False)
    results_df.to_csv(f'table_regression_{model_name}_feature_groups.csv', index=False)
    print(f"\\n{model_name} Feature Group Analysis:\\n{results_df.head(10).to_string(index=False)}\\n")

# CLASSIFICATION ANALYSIS
print("="*80)
print("CLASSIFICATION FEATURE GROUP ANALYSIS")
print("="*80)

y_binary = (y > y.median()).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42, stratify=y_binary)
X_train_temp, X_val, y_train_temp, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_temp, y_train_temp)

clf_models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2),
    'NeuralNetwork': MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
}

for model_name, model in clf_models.items():
    results = []
    for group_name, features in all_combinations:
        try:
            X_sub_train = X_train_balanced[features]
            X_sub_val = X_val[features]
            X_sub_test = X_test[features]
            
            model_clone = model.__class__(**model.get_params())
            model_clone.fit(X_sub_train, y_train_balanced)
            
            # Train metrics
            y_pred_train = model_clone.predict(X_sub_train)
            y_proba_train = model_clone.predict_proba(X_sub_train)[:, 1]
            acc_train = accuracy_score(y_train_balanced, y_pred_train)
            prec_train = precision_score(y_train_balanced, y_pred_train, zero_division=0)
            rec_train = recall_score(y_train_balanced, y_pred_train, zero_division=0)
            f1_train = f1_score(y_train_balanced, y_pred_train, zero_division=0)
            roc_train = roc_auc_score(y_train_balanced, y_proba_train)
            
            # Val metrics
            y_pred_val = model_clone.predict(X_sub_val)
            y_proba_val = model_clone.predict_proba(X_sub_val)[:, 1]
            acc_val = accuracy_score(y_val, y_pred_val)
            prec_val = precision_score(y_val, y_pred_val, zero_division=0)
            rec_val = recall_score(y_val, y_pred_val, zero_division=0)
            f1_val = f1_score(y_val, y_pred_val, zero_division=0)
            roc_val = roc_auc_score(y_val, y_proba_val)
            
            # Test metrics
            y_pred_test = model_clone.predict(X_sub_test)
            y_proba_test = model_clone.predict_proba(X_sub_test)[:, 1]
            acc_test = accuracy_score(y_test, y_pred_test)
            prec_test = precision_score(y_test, y_pred_test, zero_division=0)
            rec_test = recall_score(y_test, y_pred_test, zero_division=0)
            f1_test = f1_score(y_test, y_pred_test, zero_division=0)
            roc_test = roc_auc_score(y_test, y_proba_test)
            
            results.append({
                'Feature_Group': group_name,
                'Accuracy_train': acc_train, 'Precision_train': prec_train, 'Recall_train': rec_train, 
                'F1_train': f1_train, 'ROC_AUC_train': roc_train,
                'Accuracy_val': acc_val, 'Precision_val': prec_val, 'Recall_val': rec_val, 
                'F1_val': f1_val, 'ROC_AUC_val': roc_val,
                'Accuracy_test': acc_test, 'Precision_test': prec_test, 'Recall_test': rec_test, 
                'F1_test': f1_test, 'ROC_AUC_test': roc_test
            })
        except Exception as e:
            print(f"Error with {group_name}: {e}")
            continue
    
    results_df = pd.DataFrame(results).sort_values('ROC_AUC_test', ascending=False)
    results_df.to_csv(f'table_classification_{model_name}_feature_groups.csv', index=False)
    print(f"\\n{model_name} Feature Group Analysis:\\n{results_df.head(10).to_string(index=False)}\\n")

print("\\nAll feature group analysis tables generated!")
PYEOF
    """
}
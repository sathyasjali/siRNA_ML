process CLASSIFICATION_ANALYSIS {
    publishDir "${params.outdir}/classification", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "*.csv"
    path "*.png"
    path "*.joblib"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    python3 <<'PYEOF'
import sys
import joblib
sys.path.insert(0, '$projectDir')
from Paper.functions_enhanced import PreProcessor
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

df = pd.read_csv('$csv')
preprocessor = PreProcessor()
df = preprocessor.encoder(df, 'onehot')

# Binarize labels at threshold 0.7 (matching notebook)
df['Label'] = (df['Label'] >= 0.7).astype(int)

# Balance using undersampling (matching notebook)
def balance_dataframe(df, label_column='Label', method='undersample', random_state=42):
    classes = df[label_column].unique()
    df_class_0 = df[df[label_column] == classes[0]]
    df_class_1 = df[df[label_column] == classes[1]]
    n_per_class = min(len(df_class_0), len(df_class_1))
    df_class_0_balanced = df_class_0.sample(n=n_per_class, random_state=random_state)
    df_class_1_balanced = df_class_1.sample(n=n_per_class, random_state=random_state)
    df_balanced = pd.concat([df_class_0_balanced, df_class_1_balanced]).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df_balanced

df_balanced = balance_dataframe(df.copy(), method='undersample')
X = df_balanced.drop(columns=['Label'])
y = df_balanced['Label']  # Labels already binarized at 0.7

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train = X_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)

# Global_ΔG distribution histogram
if 'Global_ΔG' in X.columns:
    plt.figure(figsize=(10, 6))
    class_0_feat = df_balanced[df_balanced['Label']==0]['Global_ΔG']
    class_1_feat = df_balanced[df_balanced['Label']==1]['Global_ΔG']
    
    bins = np.linspace(-15, 15, 40)
    plt.hist(class_0_feat, bins=bins, alpha=0.6, color='salmon', label='Inefficient', edgecolor='black')
    plt.hist(class_1_feat, bins=bins, alpha=0.6, color='steelblue', label='Highly Efficient', edgecolor='black')
    plt.xlabel('Global_ΔG', fontsize=12)
    plt.ylabel('Number of Observations', fontsize=12)
    plt.title('Distribution of Global_ΔG', fontsize=14)
    plt.legend(loc='upper right', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('global_dg_distribution.png', dpi=150)
    plt.close()

models = {
    'LogisticRegression': LogisticRegression(solver='liblinear', random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2)
}

results = []
plt.figure(figsize=(8, 6))

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    
    results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 
                    'Recall': rec, 'F1': f1, 'ROC_AUC': roc})
    print(f'{name}: Acc={acc:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}, ROC={roc:.3f}')
    
    # Save trained model
    joblib.dump(model, f'classification_model_{name}.joblib')
    print(f'Saved model: classification_model_{name}.joblib')
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC={roc:.3f})')

# Save metadata
metadata = {
    'feature_names': X.columns.tolist(),
    'train_test_split': {'test_size': 0.2, 'random_state': 42, 'stratify': True},
    'data_shape': {'n_samples': len(X), 'n_features': X.shape[1]},
    'class_distribution': {'train': y_train.value_counts().to_dict(), 
                          'test': y_test.value_counts().to_dict()}
}
joblib.dump(metadata, 'classification_metadata.joblib')
print('Saved metadata: classification_metadata.joblib')

pd.DataFrame(results).to_csv('classification_results.csv', index=False)

plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150)
plt.close()
PYEOF
    """
}

process CLASSIFICATION_FEATURE_IMPORTANCE {
    publishDir "${params.outdir}/classification/importance", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "*.csv"
    path "*.png"
    path "*.joblib"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    python3 <<'PYEOF'
import sys
import joblib
sys.path.insert(0, '$projectDir')
from Paper.functions_enhanced import PreProcessor
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import re

df = pd.read_csv('$csv')
preprocessor = PreProcessor()
df = preprocessor.encoder(df, 'onehot')

# Binarize labels at threshold 0.7 (matching notebook)
df['Label'] = (df['Label'] >= 0.7).astype(int)

# Balance using undersampling (matching notebook)
def balance_dataframe(df, label_column='Label', method='undersample', random_state=42):
    classes = df[label_column].unique()
    df_class_0 = df[df[label_column] == classes[0]]
    df_class_1 = df[df[label_column] == classes[1]]
    n_per_class = min(len(df_class_0), len(df_class_1))
    df_class_0_balanced = df_class_0.sample(n=n_per_class, random_state=random_state)
    df_class_1_balanced = df_class_1.sample(n=n_per_class, random_state=random_state)
    df_balanced = pd.concat([df_class_0_balanced, df_class_1_balanced]).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df_balanced

df_balanced = balance_dataframe(df.copy(), method='undersample')
X = df_balanced.drop(columns=['Label'])
y = df_balanced['Label']  # Labels already binarized at 0.7

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train = X_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)

models = {
    'LogisticRegression': LogisticRegression(solver='liblinear', random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2)
}

all_importance = {}

for name, model in models.items():
    print(f'Computing permutation importance for {name}...')
    model.fit(X_train, y_train)
    perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, scoring='roc_auc', n_jobs=2)
    
    imp_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance_Mean': perm.importances_mean,
        'Importance_Std': perm.importances_std
    }).sort_values('Importance_Mean', ascending=False)
    
    imp_df.to_csv(f'permutation_importance_{name}.csv', index=False)
    all_importance[name] = perm
    
    # Save model with importance
    joblib.dump(model, f'classification_importance_model_{name}.joblib')
    print(f'Saved importance model: classification_importance_model_{name}.joblib')
    
    # Individual box plot
    top_features = imp_df.head(10)['Feature'].tolist()
    top_idx = [list(X.columns).index(f) for f in top_features]
    
    plt.figure(figsize=(10, 6))
    plt.boxplot([perm.importances[i] for i in top_idx], 
                vert=False, labels=top_features, whis=10)
    plt.axvline(x=0, color='k', linestyle='--', linewidth=0.8)
    plt.xlabel('Decrease in ROC AUC')
    plt.title(f'Permutation Importance: {name}')
    plt.tight_layout()
    plt.savefig(f'importance_{name}.png', dpi=150)
    plt.close()

# Combined plot with highlighting (matching Figure SN.3)
fig, axes = plt.subplots(3, 1, figsize=(6, 12), sharex=True)
for idx, (name, perm) in enumerate(all_importance.items()):
    ax = axes[idx]
    imp_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance_Mean': perm.importances_mean
    }).sort_values('Importance_Mean', ascending=False)
    
    top_features = imp_df.head(10)['Feature'].tolist()
    top_idx = [list(X.columns).index(f) for f in top_features]
    
    bp = ax.boxplot([perm.importances[i] for i in top_idx], 
                     vert=False, labels=top_features, whis=10)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=0.8)
    ax.set_title(name)
    
    # Highlight P1 and P19 features in red and bold
    for label in ax.get_yticklabels():
        if re.match(r'P1[^0-9]', label.get_text()) or label.get_text().startswith('P19'):
            label.set_color('red')
            label.set_fontweight('normal')

axes[-1].set_xlabel('Decrease in ROC AUC')
fig.suptitle('Permutation Importances: Top 10 Features per Model', y=0.995)
plt.tight_layout()
plt.savefig('importance_combined.png', dpi=150)
plt.close()
PYEOF
    """
}

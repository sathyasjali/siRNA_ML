process REGRESSION_ANALYSIS {
    publishDir "${params.outdir}/regression", mode: 'copy'
    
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
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

df = pd.read_csv('$csv')
preprocessor = PreProcessor()
df = preprocessor.encoder(df, 'onehot')

X = df.drop(['Label'], axis=1)
y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# PCA analysis for Linear Regression
pca_components = [5, 10, 15, 20, 50, 75, 100, X.shape[1]]
train_r2 = []
val_r2 = []

for n in pca_components:
    if n > X.shape[1]:
        n = X.shape[1]
    pca = PCA(n_components=n)
    X_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    lr = LinearRegression()
    lr.fit(X_pca, y_train)
    train_r2.append(lr.score(X_pca, y_train))
    val_r2.append(lr.score(X_test_pca, y_test))

# Plot PCA vs R²
plt.figure(figsize=(8, 5))
plt.plot(range(len(pca_components)), train_r2, 'o-', label='Train R²')
plt.plot(range(len(pca_components)), val_r2, 's-', label='Validation R²')
plt.xticks(range(len(pca_components)), [str(x) if x < X.shape[1] else 'All' for x in pca_components])
plt.xlabel('PCA Components')
plt.ylabel('R² Score')
plt.title('Linear Regression: PCA Components vs R²')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('pca_vs_r2_linear.png', dpi=150)
plt.close()

# Train models
models = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=5),
    'SVR_linear': SVR(kernel='linear', C=0.2),
    'SVR_rbf': SVR(kernel='rbf', C=0.2),
    'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    results.append({'Model': name, 'R2': r2, 'MAE': mae, 'RMSE': rmse})
    print(f'{name}: R2={r2:.3f}, MAE={mae:.3f}, RMSE={rmse:.3f}')

    # Save trained model
    joblib.dump(model, f'regression_model_{name}.joblib')
    print(f'Saved model: regression_model_{name}.joblib')

# Save feature names and preprocessing info
metadata = {
    'feature_names': X.columns.tolist(),
    'train_test_split': {'test_size': 0.2, 'random_state': 42},
    'data_shape': {'n_samples': len(X), 'n_features': X.shape[1]}
}
joblib.dump(metadata, 'regression_metadata.joblib')
print('Saved metadata: regression_metadata.joblib')


pd.DataFrame(results).to_csv('regression_results.csv', index=False)

# Scatter plot for best model
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('True Label')
plt.ylabel('Predicted Label')
plt.title(f'Regression Prediction (R²={r2:.3f})')
plt.tight_layout()
plt.savefig('regression_scatter.png', dpi=150)
plt.close()
PYEOF
    """
}

process REGRESSION_FEATURE_IMPORTANCE {
    publishDir "${params.outdir}/regression/importance", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "*.csv"
    path "*.png"
    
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
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import re

df = pd.read_csv('$csv')
preprocessor = PreProcessor()
df = preprocessor.encoder(df, 'onehot')

X = df.drop(['Label'], axis=1)
y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=5),
    'SVR': SVR(kernel='linear', C=0.2)
}

all_importance = {}

for name, model in models.items():
    print(f'Computing permutation importance for {name}...')
    model.fit(X_train, y_train)
    perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=2)
    
    imp_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance_Mean': perm.importances_mean,
        'Importance_Std': perm.importances_std
    }).sort_values('Importance_Mean', ascending=False)
    
    imp_df.to_csv(f'permutation_importance_{name}.csv', index=False)
    all_importance[name] = perm

    # Save model with importance
    joblib.dump(model, f'regression_importance_model_{name}.joblib')
    print(f'Saved importance model: regression_importance_model_{name}.joblib')

    
    # Individual box plot
    top_features = imp_df.head(10)['Feature'].tolist()
    top_idx = [list(X.columns).index(f) for f in top_features]
    
    plt.figure(figsize=(10, 6))
    plt.boxplot([perm.importances[i] for i in top_idx], 
                vert=False, labels=top_features, whis=10)
    plt.axvline(x=0, color='k', linestyle='--', linewidth=0.8)
    plt.xlabel('Decrease in R²')
    plt.title(f'Permutation Importance: {name}')
    plt.tight_layout()
    plt.savefig(f'importance_{name}.png', dpi=150)
    plt.close()

# Combined plot with highlighting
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
    
    # Highlight P1 and P19 features
    for label in ax.get_yticklabels():
        if re.match(r'P1[^0-9]', label.get_text()) or label.get_text().startswith('P19'):
            label.set_color('red')

axes[-1].set_xlabel('Decrease in R²')
fig.suptitle('Permutation Importances: Top 10 Features per Model', y=0.995)
plt.tight_layout()
plt.savefig('importance_combined.png', dpi=150)
plt.close()
PYEOF
    """
}
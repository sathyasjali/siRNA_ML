process GENERATE_PRIMARY_FIGURES {
    publishDir "${params.outdir}/primary_figures", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "fig1_*.png"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    python3 <<'PYEOF'
import sys
sys.path.insert(0, '$projectDir')
from Paper.functions_enhanced import FeaturesExtractor, PreProcessor
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
from itertools import combinations
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('$csv')
processor = PreProcessor()
df = processor.preprocess(df)
df = processor.encoder(df, 'onehot', primes=False)

extractor = FeaturesExtractor('$projectDir/Paper/data.fasta')
feature_categories = extractor.generate_feature_categories(df)

X = df.drop(columns=["Label"])
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("Finding best feature combination for SVR...")

results = []
for r in range(1, len(feature_categories) + 1):
    for combo in combinations(feature_categories.keys(), r):
        combo_name = ' + '.join(combo)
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
            ('svr', SVR(kernel='rbf', C=1.0, epsilon=0.01, gamma='scale'))
        ])

        scores = cross_validate(pipeline, X_train_subset, y_train, cv=kf,
                                scoring=['r2'], return_train_score=True)

        pipeline.fit(X_train_subset, y_train)
        y_test_pred = pipeline.predict(X_test_subset)
        test_r = pearsonr(y_test, y_test_pred)[0]

        results.append({
            'Feature_Group': combo_name,
            'R_test': test_r
        })

results_svm = pd.DataFrame(results)
results_svm.sort_values(by='R_test', ascending=False, inplace=True)

best_combo_name = results_svm.iloc[0]['Feature_Group']
print(f"Best feature combination: {best_combo_name} (R_test={results_svm.iloc[0]['R_test']:.4f})")

best_combo_keys = [k.strip() for k in best_combo_name.split('+')]
best_features = sum([feature_categories[k] for k in best_combo_keys], [])

X_train_best = X_train[best_features]
X_test_best = X_test[best_features]

numeric_continuous_cols = X_train_best.select_dtypes(exclude=['bool']).columns.tolist()
onehot_cols = X_train_best.select_dtypes(include=['bool']).columns.tolist()

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_continuous_cols),
    ('onehot', 'passthrough', onehot_cols)
])

pipeline = Pipeline([
    ('preproc', preprocessor),
    ('svr', SVR(kernel='rbf', C=1.0, epsilon=0.01, gamma='scale'))
])

pipeline.fit(X_train_best, y_train)

result = permutation_importance(pipeline, X_test_best, y_test, 
                                 n_repeats=10, random_state=42, scoring='r2')

sorted_importances_idx = result.importances_mean.argsort()
importances_svr = pd.DataFrame(
    result.importances[sorted_importances_idx].T,
    columns=X_train_best.columns[sorted_importances_idx]
)

top10 = importances_svr.iloc[:, -10:]

fig, ax = plt.subplots(figsize=(8, 6))
top10.plot.box(vert=False, whis=10, ax=ax)
ax.set_xlabel("Decrease in R\u00b2")
ax.axvline(x=0, color="k", linestyle="--", lw=1)

combo_short = best_combo_name.replace(' + ', '').replace(' ', '')
combo_short = combo_short.replace('Composition', 'C').replace('Motifs', 'M')
combo_short = combo_short.replace('Thermodynamics', 'T').replace('Structure', 'S')

ax.set_title(f"Permutation Importances (top 10 features)")

# Highlight P1 and P19 position-specific nucleotides
import re
for label in ax.get_yticklabels():
    text = label.get_text()
    if re.match(r'^P1(?![0-9])', text) or text.startswith('P19'):
        label.set_color('red')
        label.set_fontweight('normal')
plt.tight_layout()
plt.savefig(f'fig1_permutation_importance_svr_{combo_short.lower()}.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"Figure 1 saved: fig1_permutation_importance_svr_{combo_short.lower()}.png")
PYEOF
    """
}
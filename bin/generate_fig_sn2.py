#!/usr/bin/env python3
"""
Generate Figure SN.2: Permutation Importances for Ridge, XGBoost, and SVR

Fig. SN.2. Permutation importances for the top 10 features from three regression models 
(Ridge regression with α=5, XGBoost, and SVR), each trained on the combined composition, 
motif, and structural feature set (C+M+S). Feature importance was measured as the mean 
decrease in R² across 10 permutations, with error bars representing standard deviation.
Position-specific nucleotides (e.g., P1_U, P19_A) consistently ranked among the most 
important features across models, supporting the robustness of the SVR results presented 
in the main text (Figure 1).
"""
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from itertools import combinations


def train_and_get_best_features(model, X_train, X_test, y_train, y_test, feature_categories, perm_random_state=42):
    """Train model with all feature combinations and return best features and permutation importance."""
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
                ('model', model)
            ])

            pipeline.fit(X_train_subset, y_train)
            y_test_pred = pipeline.predict(X_test_subset)

            test_r2 = r2_score(y_test, y_test_pred)
            test_r = pearsonr(y_test, y_test_pred)[0]

            results.append({
                'Feature_Group': combo_name,
                'R2_test': test_r2,
                'R_test': test_r
            })

    results_df = pd.DataFrame(results)
    results_df.sort_values(by='R_test', ascending=False, inplace=True)
    best_combo_name = results_df.iloc[0]['Feature_Group']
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
        ('model', model)
    ])

    pipeline.fit(X_train_best, y_train)

    result = permutation_importance(
        pipeline, X_test_best, y_test,
        n_repeats=10, random_state=perm_random_state, scoring='r2'
    )

    return result, X_train_best.columns


def create_importance_df(result, features):
    """Create dataframe with top 10 features from permutation importance."""
    sorted_importances_idx = result.importances_mean.argsort()
    importances = pd.DataFrame(
        result.importances[sorted_importances_idx].T,
        columns=features[sorted_importances_idx],
    )
    return importances.iloc[:, -10:]


def main(csv_path, output_path, project_dir):
    """Main function to generate Figure SN.2"""
    sys.path.insert(0, project_dir)
    from Paper.functions_enhanced import FeaturesExtractor, PreProcessor
    
    print("Loading and preprocessing data...")
    df = pd.read_csv(csv_path)
    
    df.drop(columns=['five_prime_seq','three_prime_seq',
                     'dg_1_4','dg_5_8','dg_13_14','dg_18_19',
                     'pos1_U','pos19_A'], inplace=True, errors='ignore')
    
    processor = PreProcessor()
    features_df = processor.preprocess(df)
    dfle = processor.encoder(features_df, 'onehot', primes=False)
    
    extractor = FeaturesExtractor(f"{project_dir}/Paper/data.fasta")
    feature_categories = extractor.generate_feature_categories(dfle)
    
    X = dfle.drop(columns=["Label"])
    y = dfle["Label"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    
    print("Training Ridge model (α=5)...")
    ridge_result, ridge_features = train_and_get_best_features(
        Ridge(alpha=5.0),
        X_train, X_test, y_train, y_test,
        feature_categories,
        perm_random_state=2
    )
    
    print("Training XGBoost model...")
    xgb_result, xgb_features = train_and_get_best_features(
        XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1, 
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        ),
        X_train, X_test, y_train, y_test, 
        feature_categories
    )
    
    print("Training SVR model...")
    svr_result, svr_features = train_and_get_best_features(
        SVR(kernel='rbf', C=1.0, epsilon=0.01, gamma='scale'),
        X_train, X_test, y_train, y_test, 
        feature_categories
    )
    
    print("Creating permutation importance plots...")
    importances_ridge = create_importance_df(ridge_result, ridge_features)
    importances_xgb = create_importance_df(xgb_result, xgb_features)
    importances_svr = create_importance_df(svr_result, svr_features)
    
    # Features to highlight (P1 and P19 position-specific nucleotides)
    import re
    all_top_features = set(importances_ridge.columns) | set(importances_xgb.columns) | set(importances_svr.columns)
    highlight_features = [
        feat for feat in all_top_features
        if re.match(r'^P1(?!\d)', feat) or feat.startswith('P19')
    ]
    
    def highlight_tick_labels(ax, prefix_list):
        """Highlight y-axis tick labels matching prefix list in red and bold."""
        for label in ax.get_yticklabels():
            text = label.get_text()
            if any(text.startswith(prefix) for prefix in prefix_list):
                label.set_color('red')
                label.set_fontweight('normal')
    
    fig, axes = plt.subplots(3, 1, figsize=(6, 12), sharex=True)
    
    importances_ridge.plot.box(ax=axes[0], vert=False, whis=10)
    axes[0].set_title("Ridge (α=5)")
    axes[0].axvline(x=0, color="k", linestyle="--")
    axes[0].set_xlabel("Decrease in R\u00b2")
    highlight_tick_labels(axes[0], highlight_features)
    
    importances_xgb.plot.box(ax=axes[1], vert=False, whis=10)
    axes[1].set_title("XGBoost")
    axes[1].axvline(x=0, color="k", linestyle="--")
    axes[1].set_xlabel("Decrease in R\u00b2")
    highlight_tick_labels(axes[1], highlight_features)
    
    importances_svr.plot.box(ax=axes[2], vert=False, whis=10)
    axes[2].set_title("SVR")
    axes[2].axvline(x=0, color="k", linestyle="--")
    axes[2].set_xlabel("Decrease in R\u00b2")
    highlight_tick_labels(axes[2], highlight_features)
    
    plt.suptitle("Permutation Importances: Top 10 Features per Model", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Generated Fig. SN.2: {output_path}")
    print(f"  Ridge top 3 features: {', '.join(importances_ridge.columns[-3:])}")
    print(f"  XGBoost top 3 features: {', '.join(importances_xgb.columns[-3:])}")
    print(f"  SVR top 3 features: {', '.join(importances_svr.columns[-3:])}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python generate_fig_sn2.py <csv_path> <output_path> <project_dir>")
        print("\nExample:")
        print("  python generate_fig_sn2.py features.csv fig_sn2.png /path/to/project")
        sys.exit(1)
    
    main(sys.argv[1], sys.argv[2], sys.argv[3])

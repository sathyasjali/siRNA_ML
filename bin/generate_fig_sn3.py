#!/usr/bin/env python3
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from itertools import combinations

def train_and_get_best_features(model, X_train, X_test, y_train, y_test, feature_categories):
    results = []
    for r in range(1, len(feature_categories) + 1):
        for combo in combinations(feature_categories.keys(), r):
            combo_name = " + ".join(combo)
            feature_subset = []
            for group in combo:
                feature_subset += feature_categories[group]
            X_train_subset = X_train[feature_subset]
            X_test_subset = X_test[feature_subset]
            numeric_continuous_cols = X_train_subset.select_dtypes(exclude=["bool"]).columns.tolist()
            onehot_cols = X_train_subset.select_dtypes(include=["bool"]).columns.tolist()
            preprocessor = ColumnTransformer([("num", StandardScaler(), numeric_continuous_cols), ("onehot", "passthrough", onehot_cols)])
            pipeline = Pipeline([("preproc", preprocessor), ("model", model)])
            pipeline.fit(X_train_subset, y_train)
            y_prob = pipeline.predict_proba(X_test_subset)[:, 1]
            test_roc_auc = roc_auc_score(y_test, y_prob)
            results.append({"Feature_Group": combo_name, "ROC_AUC_test": test_roc_auc})
    results_df = pd.DataFrame(results)
    results_df.sort_values(by="ROC_AUC_test", ascending=False, inplace=True)
    best_combo_name = results_df.iloc[0]["Feature_Group"]
    best_combo_keys = [k.strip() for k in best_combo_name.split("+")]
    best_features = sum([feature_categories[k] for k in best_combo_keys], [])
    X_train_best = X_train[best_features]
    X_test_best = X_test[best_features]
    numeric_continuous_cols = X_train_best.select_dtypes(exclude=["bool"]).columns.tolist()
    onehot_cols = X_train_best.select_dtypes(include=["bool"]).columns.tolist()
    preprocessor = ColumnTransformer([("num", StandardScaler(), numeric_continuous_cols), ("onehot", "passthrough", onehot_cols)])
    pipeline = Pipeline([("preproc", preprocessor), ("model", model)])
    pipeline.fit(X_train_best, y_train)
    result = permutation_importance(pipeline, X_test_best, y_test, n_repeats=10, random_state=42, scoring="r2")
    return result, X_train_best.columns

def create_importance_df(result, features):
    sorted_importances_idx = result.importances_mean.argsort()
    importances = pd.DataFrame(result.importances[sorted_importances_idx].T, columns=features[sorted_importances_idx])
    return importances.iloc[:, -10:]

def main(csv_path, output_path, project_dir):
    sys.path.insert(0, project_dir)
    from Paper.functions_enhanced import FeaturesExtractor, PreProcessor
    print("Loading and preprocessing data...")
    df = pd.read_csv(csv_path)
    df.drop(columns=["five_prime_seq","three_prime_seq","dg_1_4","dg_5_8","dg_13_14","dg_18_19","pos1_U","pos19_A"], inplace=True, errors="ignore")
    processor = PreProcessor()
    features_df = processor.preprocess(df)
    dfle = processor.encoder(features_df, "onehot", primes=False)
    extractor = FeaturesExtractor(f"{project_dir}/Paper/data.fasta")
    feature_categories = extractor.generate_feature_categories(dfle)
    X = dfle.drop(columns=["Label"])
    y = (dfle["Label"] > 0.7).astype(int)  # Binarize: 1 if > 0.7, else 0
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    print("Training Logistic Regression model...")
    lr_result, lr_features = train_and_get_best_features(LogisticRegression(solver="liblinear", random_state=42), X_train, X_test, y_train, y_test, feature_categories)
    print("Training SVM model...")
    svm_result, svm_features = train_and_get_best_features(SVC(kernel="rbf", probability=True, random_state=42), X_train, X_test, y_train, y_test, feature_categories)
    print("Training Random Forest model...")
    rf_result, rf_features = train_and_get_best_features(RandomForestClassifier(n_estimators=100, random_state=42), X_train, X_test, y_train, y_test, feature_categories)
    print("Creating permutation importance plots...")
    importances_lr = create_importance_df(lr_result, lr_features)
    importances_svm = create_importance_df(svm_result, svm_features)
    importances_rf = create_importance_df(rf_result, rf_features)
    fig, axes = plt.subplots(3, 1, figsize=(6, 12), sharex=True)
    importances_lr.plot.box(ax=axes[0], vert=False, whis=10)
    axes[0].set_title("Logistic Regression")
    axes[0].axvline(x=0, color="k", linestyle="--")
    axes[0].set_xlabel(r"Decrease in $R^2$")
    importances_svm.plot.box(ax=axes[1], vert=False, whis=10)
    axes[1].set_title("SVM")
    axes[1].axvline(x=0, color="k", linestyle="--")
    axes[1].set_xlabel(r"Decrease in $R^2$")
    importances_rf.plot.box(ax=axes[2], vert=False, whis=10)
    axes[2].set_title("Random Forest")
    axes[2].axvline(x=0, color="k", linestyle="--")
    axes[2].set_xlabel(r"Decrease in $R^2$")
    plt.suptitle("Permutation Importances: Top 10 Features per Model", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nGenerated Fig. SN.3: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python generate_fig_sn3.py <csv_path> <output_path> <project_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
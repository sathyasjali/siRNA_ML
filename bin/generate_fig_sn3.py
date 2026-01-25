#!/usr/bin/env python3
import sys, pandas as pd, numpy as np, matplotlib.pyplot as plt, re
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from itertools import combinations

def balance_dataframe(df, label_column='Label', method='undersample', random_state=42):
    classes = df[label_column].unique()
    if len(classes) != 2:
        raise ValueError("Binary classification only")
    df_c0 = df[df[label_column] == classes[0]]
    df_c1 = df[df[label_column] == classes[1]]
    n = min(len(df_c0), len(df_c1)) if method == 'undersample' else max(len(df_c0), len(df_c1))
    return pd.concat([df_c0.sample(n=min(n, len(df_c0)), random_state=random_state),
                      df_c1.sample(n=min(n, len(df_c1)), random_state=random_state)]).sample(frac=1, random_state=random_state).reset_index(drop=True)

def find_best_and_importance(model, X_tr, X_te, y_tr, y_te, feat_cats, skf):
    results = []
    for r in range(1, len(feat_cats) + 1):
        for combo in combinations(feat_cats.keys(), r):
            combo_name = ' + '.join(combo)
            feats = sum([feat_cats[g] for g in combo], [])
            X_tr_sub, X_te_sub = X_tr[feats], X_te[feats]
            num_cols = X_tr_sub.select_dtypes(exclude=['bool']).columns.tolist()
            bool_cols = X_tr_sub.select_dtypes(include=['bool']).columns.tolist()
            prep = ColumnTransformer([('num', StandardScaler(), num_cols), ('onehot', 'passthrough', bool_cols)])
            pipe = Pipeline([('preproc', prep), ('model', model)])
            cross_validate(pipe, X_tr_sub, y_tr, cv=skf, scoring=['roc_auc'], return_train_score=True)
            pipe.fit(X_tr_sub, y_tr)
            results.append({'Feature_Group': combo_name, 'ROC_AUC_test': roc_auc_score(y_te, pipe.predict_proba(X_te_sub)[:, 1])})
    results_df = pd.DataFrame(results).sort_values('ROC_AUC_test', ascending=False)
    best_feats = sum([feat_cats[k.strip()] for k in results_df.iloc[0]['Feature_Group'].split('+')], [])
    X_best, X_te_best = X_tr[best_feats], X_te[best_feats]
    num_cols = X_best.select_dtypes(exclude=['bool']).columns.tolist()
    bool_cols = X_best.select_dtypes(include=['bool']).columns.tolist()
    prep = ColumnTransformer([('num', StandardScaler(), num_cols), ('onehot', 'passthrough', bool_cols)])
    pipe = Pipeline([('preproc', prep), ('model', model)])
    pipe.fit(X_best, y_tr)
    result = permutation_importance(pipe, X_te_best, y_te, n_repeats=10, random_state=42, scoring='r2')
    idx = result.importances_mean.argsort()
    return pd.DataFrame(result.importances[idx].T, columns=X_best.columns[idx]).iloc[:, -10:]

def main(csv_path, output_path, project_dir):
    sys.path.insert(0, project_dir)
    from Paper.functions_enhanced import FeaturesExtractor, PreProcessor
    print("Loading...")
    df = pd.read_csv(csv_path)
    df.drop(columns=['five_prime_seq','three_prime_seq','dg_1_4','dg_5_8','dg_13_14','dg_18_19','pos1_U','pos19_A'], inplace=True, errors='ignore')
    dfle = PreProcessor().encoder(PreProcessor().preprocess(df), 'onehot')
    feat_cats = FeaturesExtractor(f"{project_dir}/Paper/data.fasta").generate_feature_categories(dfle)
    dfle['Label'] = (dfle['Label'] >= 0.7).astype(int)
    print("Balancing...")
    df_bal = balance_dataframe(dfle, method='undersample')
    X, y = df_bal.drop(columns=['Label']), df_bal['Label']
    print("Splitting...")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    X_tr = X_tr.reset_index(drop=True)
    y_tr = y_tr.reset_index(drop=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("Training LR...")
    imp_lr = find_best_and_importance(LogisticRegression(solver='liblinear', random_state=42), X_tr, X_te, y_tr, y_te, feat_cats, skf)
    print("Training SVM...")
    imp_svm = find_best_and_importance(SVC(kernel='rbf', probability=True, random_state=42), X_tr, X_te, y_tr, y_te, feat_cats, skf)
    print("Training RF...")
    imp_rf = find_best_and_importance(RandomForestClassifier(n_estimators=100, random_state=42), X_tr, X_te, y_tr, y_te, feat_cats, skf)
    print("Plotting...")
    hl_feats = [f for f in (set(imp_lr.columns) | set(imp_svm.columns) | set(imp_rf.columns)) if re.match(r'^P1(?!\d)', f) or f.startswith('P19')]
    fig, axes = plt.subplots(3, 1, figsize=(6, 12), sharex=True)
    def hl_ticks(ax, pref):
        for lbl in ax.get_yticklabels():
            if any(lbl.get_text().startswith(p) for p in pref):
                lbl.set_color('red')
    imp_lr.plot.box(ax=axes[0], vert=False, whis=10)
    axes[0].set_title("Logistic Regression")
    axes[0].axvline(x=0, color="k", linestyle="--")
    axes[0].set_xlabel(r"Decrease in $R^2$")
    hl_ticks(axes[0], hl_feats)
    imp_svm.plot.box(ax=axes[1], vert=False, whis=10)
    axes[1].set_title("SVM")
    axes[1].axvline(x=0, color="k", linestyle="--")
    axes[1].set_xlabel(r"Decrease in $R^2$")
    hl_ticks(axes[1], hl_feats)
    imp_rf.plot.box(ax=axes[2], vert=False, whis=10)
    axes[2].set_title("Random Forest")
    axes[2].axvline(x=0, color="k", linestyle="--")
    axes[2].set_xlabel(r"Decrease in $R^2$")
    hl_ticks(axes[2], hl_feats)
    plt.suptitle("Permutation Importances: Top 10 Features per Model", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Generated: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: generate_fig_sn3.py <csv> <output> <project_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
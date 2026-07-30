"""
Baseline model comparison for the PIAA-vs-GIAA (A/B/C) classification task.

Deviates from CLAUDE.md's "no source code" note by design (user request) —
this stage was data-only until this script.

Features (X): the 6 per-user behavioral columns —
    consistency_mae, consistency_n_pairs, early_divergence_mae,
    early_n_items, typicality_1, typicality_0
Target (y): `label` column (A/B/C) from a label/{genre}/label_*.csv file,
    joined on uid == user_id.

Models, all with explicit class-imbalance config (per user request — only
models that NEED explicit config, i.e. none run with library defaults):
    - RandomForest      class_weight='balanced'
    - LogisticRegression class_weight='balanced' (+ StandardScaler)
    - SVM (RBF)         class_weight='balanced' (+ StandardScaler)
    - LightGBM          class_weight='balanced'
    - CatBoost          auto_class_weights='Balanced'
    - XGBoost           manual sample_weight (compute_sample_weight('balanced', y))

CV: Stratified K-fold (k=5), macro-F1 as primary metric (imbalance-aware,
unlike accuracy). Repeated 5x with different seeds to reduce fold-split
noise given the tiny per-fold minority counts (n=129 per genre).
"""

import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "consistency_mae",
    "consistency_n_pairs",
    "early_divergence_mae",
    "early_n_items",
    "typicality_1",
    "typicality_0",
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(ROOT, "feature")
LABEL_DIR = os.path.join(ROOT, "label")
RESULTS_CSV = os.path.join(ROOT, "results", "model_comparison.csv")

N_SPLITS = 5
N_REPEATS = 5
CLASSES = ["A", "B", "C"]


def build_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42
        ),
        "LogisticRegression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=5000, random_state=42
            )),
        ]),
        "SVM_RBF": Pipeline([
            ("scale", StandardScaler()),
            ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=42)),
        ]),
        "LightGBM": LGBMClassifier(
            class_weight="balanced", verbose=-1, random_state=42
        ),
        "CatBoost": CatBoostClassifier(
            auto_class_weights="Balanced", verbose=False, random_state=42
        ),
        "XGBoost": XGBClassifier(
            eval_metric="mlogloss", random_state=42
        ),
    }


def load_features(genre):
    path = os.path.join(FEATURE_DIR, genre, f"{genre}_behavioral.csv")
    df = pd.read_csv(path)
    return df[["user_id"] + FEATURE_COLS]


def load_label_files():
    return sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))


def parse_label_filename(path):
    name = os.path.basename(path).replace("label_", "").replace(".csv", "")
    genre, metric, method, thresh = name.split("_")
    return genre, metric, method, thresh.replace("t", "")


def run_cv(X, y_encoded, model_name, model_template, sample_weight_needed):
    fold_macro_f1 = []
    per_class_f1 = {c: [] for c in range(len(CLASSES))}

    for repeat in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=repeat)
        for train_idx, test_idx in skf.split(X, y_encoded):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

            model = clone_model(model_template)

            if sample_weight_needed:
                sw = compute_sample_weight("balanced", y_train)
                model.fit(X_train, y_train, sample_weight=sw)
            else:
                model.fit(X_train, y_train)

            pred = model.predict(X_test)
            fold_macro_f1.append(f1_score(y_test, pred, average="macro", zero_division=0))
            per_c = f1_score(
                y_test, pred, average=None, labels=list(range(len(CLASSES))), zero_division=0
            )
            for c, v in enumerate(per_c):
                per_class_f1[c].append(v)

    return fold_macro_f1, per_class_f1


def clone_model(model_template):
    from sklearn.base import clone
    return clone(model_template)


def main():
    label_files = load_label_files()
    results = []

    for label_path in label_files:
        genre, metric, method, thresh = parse_label_filename(label_path)

        feat_df = load_features(genre)
        label_df = pd.read_csv(label_path)

        merged = label_df.merge(
            feat_df, left_on="uid", right_on="user_id", how="inner"
        )
        if len(merged) != len(label_df):
            print(f"WARN join dropped rows: {label_path} "
                  f"{len(label_df)} -> {len(merged)}")

        X = merged[FEATURE_COLS].to_numpy(dtype=float)
        le = LabelEncoder()
        le.fit(CLASSES)
        y_encoded = le.transform(merged["label"].to_numpy())

        models = build_models()
        for model_name, model_template in models.items():
            sample_weight_needed = model_name == "XGBoost"
            fold_scores, per_class = run_cv(
                X, y_encoded, model_name, model_template, sample_weight_needed
            )

            row = {
                "genre": genre,
                "metric": metric,
                "method": method,
                "threshold": thresh,
                "model": model_name,
                "macro_f1_mean": np.mean(fold_scores),
                "macro_f1_std": np.std(fold_scores),
                "f1_A": np.mean(per_class[0]),
                "f1_B": np.mean(per_class[1]),
                "f1_C": np.mean(per_class[2]),
            }
            results.append(row)
            print(
                f"{genre:8s} {metric:4s} {method:4s} t{thresh:5s} "
                f"{model_name:20s} macroF1={row['macro_f1_mean']:.3f}"
                f"±{row['macro_f1_std']:.3f}  "
                f"A={row['f1_A']:.2f} B={row['f1_B']:.2f} C={row['f1_C']:.2f}"
            )

    out_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    out_df.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved {len(out_df)} rows -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()

"""
Binary variant of train_models.py: A vs (B+C) merged.

Rationale: 3-class B is often too small (as low as 7 samples) for the
model to learn. Collapsing B+C into "not-A" reframes the question as
"does personalization clearly help or not", trading resolution for a
less starved minority class. See train_models.py for full setup notes
(features, CV scheme, per-model imbalance config) — unchanged here.

Writes to a separate results file; does not touch train_models.py's
results/model_comparison.csv.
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
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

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
    "giaa_srocc",
    "giaa_ccc",
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(ROOT, "feature")
LABEL_DIR = os.path.join(ROOT, "label")
RESULTS_CSV = os.path.join(ROOT, "results", "model_comparison_binary_ratio.csv")

N_SPLITS = 5
N_REPEATS = 5
CLASSES = ["A", "notA"]


def build_models():
    # class_weight left unset here — run_cv injects an EXPLICIT weight dict
    # computed from the actual per-fold train class counts (true inverse-
    # frequency ratio), instead of each library's own 'balanced' heuristic
    # (which differ: sklearn uses n/(k*count), CatBoost's auto_class_weights
    # uses max_count/count — not the same numbers).
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=42
        ),
        "LogisticRegression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=42)),
        ]),
        "SVM_RBF": Pipeline([
            ("scale", StandardScaler()),
            ("clf", SVC(kernel="rbf", random_state=42)),
        ]),
        "LightGBM": LGBMClassifier(verbose=-1, random_state=42),
        "CatBoost": CatBoostClassifier(verbose=False, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    }


def load_features(genre):
    path = os.path.join(FEATURE_DIR, genre, f"{genre}_behavioral.csv")
    df = pd.read_csv(path)
    tier1 = pd.read_csv(os.path.join(FEATURE_DIR, genre, "tier1_features.csv"))
    df = df.merge(tier1[["user_id", "giaa_srocc", "giaa_ccc"]], on="user_id", how="left")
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

            # true inverse-frequency ratio from THIS fold's actual train counts
            classes_present = np.array([0, 1])
            w = compute_class_weight("balanced", classes=classes_present, y=y_train)
            weight_dict = {0: w[0], 1: w[1]}

            if model_name == "CatBoost":
                model.set_params(class_weights=[weight_dict[0], weight_dict[1]])
            elif model_name in ("RandomForest", "LightGBM"):
                model.set_params(class_weight=weight_dict)
            elif model_name in ("LogisticRegression", "SVM_RBF"):
                model.set_params(clf__class_weight=weight_dict)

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
    label_files = [p for p in load_label_files() if parse_label_filename(p)[1] == "SCC"]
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
        y_binary = np.where(merged["label"].to_numpy() == "A", "A", "notA")
        le = LabelEncoder()
        le.fit(CLASSES)
        y_encoded = le.transform(y_binary)

        n_A = int((y_binary == "A").sum())
        n_notA = int((y_binary == "notA").sum())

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
                "n_A": n_A,
                "n_notA": n_notA,
                "model": model_name,
                "macro_f1_mean": np.mean(fold_scores),
                "macro_f1_std": np.std(fold_scores),
                "f1_A": np.mean(per_class[0]),
                "f1_notA": np.mean(per_class[1]),
            }
            results.append(row)
            print(
                f"{genre:8s} {metric:4s} {method:4s} t{thresh:5s} "
                f"(A={n_A} notA={n_notA}) "
                f"{model_name:20s} macroF1={row['macro_f1_mean']:.3f}"
                f"±{row['macro_f1_std']:.3f}  "
                f"A={row['f1_A']:.2f} notA={row['f1_notA']:.2f}"
            )

    out_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    out_df.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved {len(out_df)} rows -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()

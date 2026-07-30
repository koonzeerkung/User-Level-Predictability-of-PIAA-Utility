"""
Base+eng feature model comparison for the PIAA-vs-GIAA (A/B/C) task.

Sibling of train_models.py, but:
  - Features (X): the FULL 17-column base+engineered set from
    {genre}_c_features.csv (behavioral/base + rating/picture engineered),
    everything except user_id.
  - Models: RandomForest, XGBoost, CatBoost only (per user request).
  - Labels: SCC metric only (SCC-focus), both methods (ICI/MIR) x both
    thresholds (0.05/0.1), all 3 genres.

Target (y): `label` (A/B/C) from label/{genre}/label_{genre}_SCC_*.csv,
joined on uid == user_id.

CV: StratifiedKFold(k=5) x 5 repeats, macro-F1 primary (imbalance-aware),
n=129 per genre. Class imbalance handled explicitly per model.
"""

import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from catboost import CatBoostClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
RESULTS_CSV = os.path.join(ROOT, "results", "model_comparison_base_eng.csv")

N_SPLITS = 5
N_REPEATS = 5
CLASSES = ["A", "B", "C"]


def build_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            eval_metric="mlogloss", random_state=42
        ),  # class imbalance via manual sample_weight in run_cv
        "CatBoost": CatBoostClassifier(
            auto_class_weights="Balanced", verbose=False, random_state=42
        ),
    }


def load_features(genre):
    """All 17 base+eng columns from {genre}_c_features.csv (drop user_id)."""
    path = os.path.join(ROOT, f"{genre}_c_features.csv")
    df = pd.read_csv(path)
    feat_cols = [c for c in df.columns if c != "user_id"]
    return df, feat_cols


def load_label_files():
    # SCC only (SCC-focus); both methods, both thresholds, all genres.
    return sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*_SCC_*.csv")))


def parse_label_filename(path):
    name = os.path.basename(path).replace("label_", "").replace(".csv", "")
    genre, metric, method, thresh = name.split("_")
    return genre, metric, method, thresh.replace("t", "")


def run_cv(X, y, model_name, model_template):
    sw_needed = model_name == "XGBoost"
    macro_f1, acc = [], []
    per_class = {c: [] for c in range(len(CLASSES))}
    for repeat in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=repeat)
        for tr, te in skf.split(X, y):
            model = clone(model_template)
            if sw_needed:
                sw = compute_sample_weight("balanced", y[tr])
                model.fit(X[tr], y[tr], sample_weight=sw)
            else:
                model.fit(X[tr], y[tr])
            pred = model.predict(X[te])
            macro_f1.append(f1_score(y[te], pred, average="macro", zero_division=0))
            acc.append(accuracy_score(y[te], pred))
            per_c = f1_score(
                y[te], pred, average=None,
                labels=list(range(len(CLASSES))), zero_division=0,
            )
            for c, v in enumerate(per_c):
                per_class[c].append(v)
    return macro_f1, acc, per_class


def main():
    results = []
    for label_path in load_label_files():
        genre, metric, method, thresh = parse_label_filename(label_path)
        feat_df, feat_cols = load_features(genre)
        label_df = pd.read_csv(label_path)

        merged = label_df.merge(feat_df, left_on="uid", right_on="user_id", how="inner")
        if len(merged) != len(label_df):
            print(f"WARN join dropped rows: {label_path} {len(label_df)} -> {len(merged)}")

        X = merged[feat_cols].to_numpy(dtype=float)
        le = LabelEncoder(); le.fit(CLASSES)
        y = le.transform(merged["label"].to_numpy())

        for model_name, tmpl in build_models().items():
            f1s, accs, per_class = run_cv(X, y, model_name, tmpl)
            row = {
                "genre": genre, "metric": metric, "method": method, "threshold": thresh,
                "model": model_name, "n_features": len(feat_cols),
                "macro_f1_mean": np.mean(f1s), "macro_f1_std": np.std(f1s),
                "accuracy_mean": np.mean(accs),
                "f1_A": np.mean(per_class[0]),
                "f1_B": np.mean(per_class[1]),
                "f1_C": np.mean(per_class[2]),
            }
            results.append(row)
            print(
                f"{genre:8s} SCC {method:4s} t{thresh:5s} {model_name:13s} "
                f"macroF1={row['macro_f1_mean']:.3f}±{row['macro_f1_std']:.3f} "
                f"acc={row['accuracy_mean']:.3f}  "
                f"A={row['f1_A']:.2f} B={row['f1_B']:.2f} C={row['f1_C']:.2f}"
            )

    out = pd.DataFrame(results)
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    out.to_csv(RESULTS_CSV, index=False)
    print(f"\nwrote {RESULTS_CSV}  ({len(out)} rows)")


if __name__ == "__main__":
    main()

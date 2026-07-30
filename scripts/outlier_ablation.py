"""Outlier-removal ablation for the base+eng (17) feature set, SCC labels only.

Compares 4 conditions per (genre, method, threshold) file:
  - keep_AvsB      : all users, strict A-vs-B (label=='C' rows dropped)
  - keep_AvsBC     : all users, A-vs-(B+C) merged (notA)
  - dropout_AvsB   : is_outlier_both==1 users removed first, then A-vs-B
  - dropout_AvsBC  : is_outlier_both==1 users removed first, then A-vs-(B+C)

"is_outlier_both" = flagged by BOTH IsolationForest and robust-Mahalanobis
(EllipticEnvelope) in add_outlier_features.py -- the conservative/agreement
flag, ~5-7% of users per genre.

Models: RandomForest/CatBoost/XGBoost (train_base_eng.py's set). Features:
the 17 base+eng columns from {genre}_c_features.csv (user_id and the 5
outlier-detector columns themselves excluded from X in every condition --
we're testing ROW removal, not adding outlier score as a feature).

CV: StratifiedKFold(5) x 5 repeats, same as every other experiment this
session. If a class has fewer than 5 members in a given file/condition,
n_splits is reduced to min(class count, 5) (minimum 2) for that file only.
"""

import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from catboost import CatBoostClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT_CSV = os.path.join(ROOT, "results", "outlier_ablation_scc.csv")

N_REPEATS = 5
NON_FEATURE_COLS = {
    "user_id", "is_outlier_iso", "iso_score", "is_outlier_maha", "maha_score", "is_outlier_both",
}


def build_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
        "CatBoost": CatBoostClassifier(auto_class_weights="Balanced", verbose=False, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    }


def scc_label_files():
    return sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*_SCC_*.csv")))


def parse_label_filename(path):
    name = os.path.basename(path).replace("label_", "").replace(".csv", "")
    genre, metric, method, thresh = name.split("_")
    return genre, metric, method, thresh.replace("t", "")


def run_cv(X, y, model_name, tmpl):
    class_counts = np.bincount(y)
    n_splits = min(5, class_counts.min())
    if n_splits < 2:
        return None, n_splits
    f1s = []
    for repeat in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat)
        for tr, te in skf.split(X, y):
            model = clone(tmpl)
            if model_name == "XGBoost":
                sw = compute_sample_weight("balanced", y[tr])
                model.fit(X[tr], y[tr], sample_weight=sw)
            else:
                model.fit(X[tr], y[tr])
            pred = model.predict(X[te])
            f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
    return np.mean(f1s), n_splits


def main():
    rows = []
    fallback_notes = []

    for lp in scc_label_files():
        genre, metric, method, thresh = parse_label_filename(lp)
        feat_df = pd.read_csv(os.path.join(ROOT, f"{genre}_c_features.csv"))
        feat_cols = [c for c in feat_df.columns if c not in NON_FEATURE_COLS]
        label_df = pd.read_csv(lp)
        merged = label_df.merge(feat_df, left_on="uid", right_on="user_id", how="inner")

        conditions = {
            "keep_AvsB": merged[merged["label"] != "C"].copy(),
            "keep_AvsBC": merged.copy(),
            "dropout_AvsB": merged[(merged["is_outlier_both"] == 0) & (merged["label"] != "C")].copy(),
            "dropout_AvsBC": merged[merged["is_outlier_both"] == 0].copy(),
        }

        for cond_name, df in conditions.items():
            if cond_name.endswith("AvsB"):
                y = (df["label"] == "A").astype(int).to_numpy()
            else:
                y = (df["label"] == "A").astype(int).to_numpy()  # A vs notA (B+C merged)
            X = df[feat_cols].to_numpy(dtype=float)

            for model_name, tmpl in build_models().items():
                f1_mean, n_splits = run_cv(X, y, model_name, tmpl)
                if f1_mean is None:
                    fallback_notes.append(f"{cond_name} {genre} {method} t{thresh}: skipped, class too small")
                    continue
                if n_splits < 5:
                    fallback_notes.append(f"{cond_name} {genre} {method} t{thresh}: n_splits={n_splits} (class too small for 5)")
                rows.append({
                    "condition": cond_name, "genre": genre, "method": method, "threshold": thresh,
                    "model": model_name, "n_users": len(df), "macro_f1_mean": f1_mean,
                })
        print(f"done {genre} {method} t{thresh}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV} ({len(out)} rows)")

    print("\n=== aggregated: mean macro-F1 by condition x model (over 12 files) ===")
    agg = out.groupby(["condition", "model"])["macro_f1_mean"].agg(["mean", "std"]).round(4)
    print(agg.to_string())

    if fallback_notes:
        print("\n=== fallback / skip notes ===")
        for n in fallback_notes:
            print(n)


if __name__ == "__main__":
    main()

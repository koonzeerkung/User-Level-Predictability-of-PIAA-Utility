"""
A vs (B+C) binary task: measure picture-feature lift.

Two feature blocks:
  BASE6  = behavioral/typicality only
           [consistency_mae, consistency_n_pairs, early_divergence_mae,
            early_n_items, typicality_1, typicality_0]
  FULL17 = BASE6 + 11 picture/rating-derived
           [n_ratings, rating_mean, rating_std, dev_abs_mean, dev_signed_mean,
            z_abs_mean, z_std, pic_sd_mean, pic_nusers_mean, conformity_rate,
            user_crowd_corr]
  PIC11  = the picture block alone (sanity).

Target: y = 1 if label=='A' else 0  (personalization clearly helps vs not).
Labels: SCC only, both methods (ICI/MIR) x both thresholds (0.05/0.1), 3 genres.
CV: StratifiedKFold(5) x 5 repeats. Metrics: F1 of positive class (A),
ROC-AUC (imbalance-robust), accuracy. Report FULL17 vs BASE6 lift.
"""

import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from catboost import CatBoostClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
RESULTS_CSV = os.path.join(ROOT, "results", "binary_A_vs_BC_pic.csv")

N_SPLITS, N_REPEATS = 5, 5

BASE6 = [
    "consistency_mae", "consistency_n_pairs", "early_divergence_mae",
    "early_n_items", "typicality_1", "typicality_0",
]
PIC11 = [
    "n_ratings", "rating_mean", "rating_std", "dev_abs_mean", "dev_signed_mean",
    "z_abs_mean", "z_std", "pic_sd_mean", "pic_nusers_mean", "conformity_rate",
    "user_crowd_corr",
]
FEATURE_SETS = {"BASE6": BASE6, "PIC11": PIC11, "FULL17": BASE6 + PIC11}


def build_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
        "CatBoost": CatBoostClassifier(
            auto_class_weights="Balanced", verbose=False, random_state=42),
    }


def parse_label_filename(path):
    name = os.path.basename(path).replace("label_", "").replace(".csv", "")
    genre, metric, method, thresh = name.split("_")
    return genre, metric, method, thresh.replace("t", "")


def run_cv(X, y, model_name, tmpl):
    sw_needed = model_name == "XGBoost"
    f1p, auc, acc = [], [], []
    for repeat in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=repeat)
        for tr, te in skf.split(X, y):
            m = clone(tmpl)
            if sw_needed:
                m.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            else:
                m.fit(X[tr], y[tr])
            pred = m.predict(X[te])
            proba = m.predict_proba(X[te])[:, 1]
            f1p.append(f1_score(y[te], pred, pos_label=1, zero_division=0))
            acc.append(accuracy_score(y[te], pred))
            auc.append(roc_auc_score(y[te], proba) if len(set(y[te])) > 1 else np.nan)
    return np.mean(f1p), np.mean(auc), np.mean(acc)


def main():
    rows = []
    for label_path in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*_SCC_*.csv"))):
        genre, metric, method, thresh = parse_label_filename(label_path)
        feat_df = pd.read_csv(os.path.join(ROOT, f"{genre}_c_features.csv"))
        label_df = pd.read_csv(label_path)
        merged = label_df.merge(feat_df, left_on="uid", right_on="user_id", how="inner")
        y = (merged["label"].to_numpy() == "A").astype(int)
        nA = int(y.sum())
        for fs_name, cols in FEATURE_SETS.items():
            X = merged[cols].to_numpy(dtype=float)
            for model_name, tmpl in build_models().items():
                f1p, auc, acc = run_cv(X, y, model_name, tmpl)
                rows.append(dict(
                    genre=genre, method=method, threshold=thresh, nA=nA, n=len(y),
                    feat_set=fs_name, model=model_name,
                    f1_A=f1p, roc_auc=auc, accuracy=acc))
                print(f"{genre:8s} {method:3s} t{thresh:4s} A={nA:2d}/{len(y)} "
                      f"{fs_name:6s} {model_name:12s} "
                      f"f1_A={f1p:.3f} auc={auc:.3f} acc={acc:.3f}")
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    out.to_csv(RESULTS_CSV, index=False)

    # lift summary: FULL17 - BASE6, averaged over genre x method x thresh x model
    piv = out.pivot_table(index=["genre", "method", "threshold", "model"],
                          columns="feat_set", values=["f1_A", "roc_auc"])
    for met in ["f1_A", "roc_auc"]:
        lift = (piv[met]["FULL17"] - piv[met]["BASE6"])
        print(f"\n=== {met} lift FULL17 - BASE6 ===")
        print(f"mean {lift.mean():+.3f}  median {lift.median():+.3f}  "
              f"win {int((lift>0).sum())}/{len(lift)}")
        print("PIC11 vs BASE6:",
              f"{(piv[met]['PIC11']-piv[met]['BASE6']).mean():+.3f} mean")
    print(f"\nwrote {RESULTS_CSV} ({len(out)} rows)")


if __name__ == "__main__":
    main()

"""
Enriched-feature variant of train_models_binary.py (A vs B+C).

Adds engineered per-user features derived by joining user_typicality
(user_id, sample_id, score=raw rating 0-6) with picture_stats
(sample_id -> n_users, mean, sd = crowd stats). Theory: personalization
gain is driven by how far a user deviates from the crowd and how
ambiguous the images they rate are — the 6 base behavioral features only
weakly encode this.

Base features (6): consistency_mae, consistency_n_pairs,
    early_divergence_mae, early_n_items, typicality_1, typicality_0
Engineered features (added):
    n_ratings          images the user rated
    rating_mean/std    user's own rating distribution
    dev_abs_mean       mean |score - crowd_mean|      (raw deviation)
    dev_signed_mean    mean (score - crowd_mean)      (rates high/low vs crowd)
    z_abs_mean         mean |score-crowd_mean|/crowd_sd (difficulty-normalized dev)
    z_std              std of z-scores               (deviation spread)
    pic_sd_mean        mean crowd sd of rated images (image ambiguity/difficulty)
    pic_nusers_mean    mean crowd size of rated images (image popularity)
    conformity_rate    typicality_1 / (typicality_1+typicality_0)
    user_crowd_corr    corr(user score, crowd_mean)  (tracks crowd ordering?)

Same CV scheme, same 6 models, same actual-ratio class weights as
train_models_binary.py (ratio variant). Writes a separate results file;
touches no prior output.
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

BASE_FEATURES = [
    "consistency_mae",
    "consistency_n_pairs",
    "early_divergence_mae",
    "early_n_items",
    "typicality_1",
    "typicality_0",
]
ENGINEERED = [
    "n_ratings",
    "rating_mean",
    "rating_std",
    "dev_abs_mean",
    "dev_signed_mean",
    "z_abs_mean",
    "z_std",
    "pic_sd_mean",
    "pic_nusers_mean",
    "conformity_rate",
    "user_crowd_corr",
]
FEATURE_COLS = BASE_FEATURES + ENGINEERED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(ROOT, "feature")
LABEL_DIR = os.path.join(ROOT, "label")
RESULTS_CSV = os.path.join(ROOT, "results", "model_comparison_binary_enriched.csv")

N_SPLITS = 5
N_REPEATS = 5
CLASSES = ["A", "notA"]


def build_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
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


def build_enriched_features(genre):
    """One row per user_id: 6 base + engineered crowd-deviation features."""
    b = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_behavioral.csv"))
    p = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_picture_stats.csv"))
    t = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_user_typicality.csv"))

    m = t.merge(
        p.rename(columns={"mean": "pic_mean", "sd": "pic_sd", "n_users": "pic_nusers"}),
        on="sample_id", how="left",
    )
    m["dev_signed"] = m["score"] - m["pic_mean"]
    m["dev_abs"] = m["dev_signed"].abs()
    # difficulty-normalized deviation; guard crowd_sd==0
    safe_sd = m["pic_sd"].replace(0, np.nan)
    m["z"] = m["dev_signed"] / safe_sd

    def per_user(grp):
        # correlation needs variance in both series
        if grp["score"].nunique() > 1 and grp["pic_mean"].nunique() > 1:
            corr = grp["score"].corr(grp["pic_mean"])
        else:
            corr = 0.0
        return pd.Series({
            "n_ratings": len(grp),
            "rating_mean": grp["score"].mean(),
            "rating_std": grp["score"].std(ddof=0),
            "dev_abs_mean": grp["dev_abs"].mean(),
            "dev_signed_mean": grp["dev_signed"].mean(),
            "z_abs_mean": grp["z"].abs().mean(),
            "z_std": grp["z"].std(ddof=0),
            "pic_sd_mean": grp["pic_sd"].mean(),
            "pic_nusers_mean": grp["pic_nusers"].mean(),
            "user_crowd_corr": corr if pd.notna(corr) else 0.0,
        })

    eng = m.groupby("user_id").apply(per_user, include_groups=False).reset_index()

    out = b.merge(eng, on="user_id", how="left")
    out["conformity_rate"] = out["typicality_1"] / (
        out["typicality_1"] + out["typicality_0"]
    ).replace(0, np.nan)
    out[FEATURE_COLS] = out[FEATURE_COLS].fillna(0.0)
    return out[["user_id"] + FEATURE_COLS]


def load_label_files():
    return sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))


def parse_label_filename(path):
    name = os.path.basename(path).replace("label_", "").replace(".csv", "")
    genre, metric, method, thresh = name.split("_")
    return genre, metric, method, thresh.replace("t", "")


def clone_model(model_template):
    from sklearn.base import clone
    return clone(model_template)


def run_cv(X, y_encoded, model_name, model_template):
    fold_macro_f1 = []
    per_class_f1 = {c: [] for c in range(len(CLASSES))}
    sample_weight_needed = model_name == "XGBoost"

    for repeat in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=repeat)
        for train_idx, test_idx in skf.split(X, y_encoded):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

            model = clone_model(model_template)
            w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
            wd = {0: w[0], 1: w[1]}
            if model_name == "CatBoost":
                model.set_params(class_weights=[wd[0], wd[1]])
            elif model_name in ("RandomForest", "LightGBM"):
                model.set_params(class_weight=wd)
            elif model_name in ("LogisticRegression", "SVM_RBF"):
                model.set_params(clf__class_weight=wd)

            if sample_weight_needed:
                sw = compute_sample_weight("balanced", y_train)
                model.fit(X_train, y_train, sample_weight=sw)
            else:
                model.fit(X_train, y_train)

            pred = model.predict(X_test)
            fold_macro_f1.append(f1_score(y_test, pred, average="macro", zero_division=0))
            per_c = f1_score(y_test, pred, average=None, labels=[0, 1], zero_division=0)
            for c, v in enumerate(per_c):
                per_class_f1[c].append(v)

    return fold_macro_f1, per_class_f1


def main():
    feat_cache = {}
    results = []

    for label_path in load_label_files():
        genre, metric, method, thresh = parse_label_filename(label_path)
        if genre not in feat_cache:
            feat_cache[genre] = build_enriched_features(genre)
        feat_df = feat_cache[genre]

        label_df = pd.read_csv(label_path)
        merged = label_df.merge(feat_df, left_on="uid", right_on="user_id", how="inner")
        if len(merged) != len(label_df):
            print(f"WARN join dropped rows: {label_path} "
                  f"{len(label_df)} -> {len(merged)}")

        X = merged[FEATURE_COLS].to_numpy(dtype=float)
        y_binary = np.where(merged["label"].to_numpy() == "A", "A", "notA")
        le = LabelEncoder(); le.fit(CLASSES)
        y_encoded = le.transform(y_binary)
        n_A = int((y_binary == "A").sum())
        n_notA = int((y_binary == "notA").sum())

        for model_name, tmpl in build_models().items():
            fold_scores, per_class = run_cv(X, y_encoded, model_name, tmpl)
            row = {
                "genre": genre, "metric": metric, "method": method, "threshold": thresh,
                "n_A": n_A, "n_notA": n_notA, "model": model_name,
                "macro_f1_mean": np.mean(fold_scores),
                "macro_f1_std": np.std(fold_scores),
                "f1_A": np.mean(per_class[0]), "f1_notA": np.mean(per_class[1]),
            }
            results.append(row)
            print(f"{genre:8s} {metric:4s} {method:4s} t{thresh:5s} "
                  f"(A={n_A} notA={n_notA}) {model_name:20s} "
                  f"macroF1={row['macro_f1_mean']:.3f}±{row['macro_f1_std']:.3f}  "
                  f"A={row['f1_A']:.2f} notA={row['f1_notA']:.2f}")

    out_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    out_df.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved {len(out_df)} rows -> {RESULTS_CSV}")
    print(f"Features used ({len(FEATURE_COLS)}): {FEATURE_COLS}")


if __name__ == "__main__":
    main()

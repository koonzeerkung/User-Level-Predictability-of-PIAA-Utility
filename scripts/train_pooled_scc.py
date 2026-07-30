"""
SCC-only, genre POOLED with domain as a feature (A vs B+C binary).

Instead of training one model per genre (129 users), pool all three genres
for each (method, threshold) SCC combo -> 387 users, and add genre as a
one-hot feature (genre_art, genre_fashion; scenery = reference). Bigger n
grows the minority-A count and lets the model share signal across genres
while still keying on genre when it matters.

Champion feature set base+eng (17) + 2 genre dummies = 19 features, 387 rows.

Compares three things per (method,threshold):
  - pooled+genre : this approach, macroF1 on pooled stratified folds
  - pooled, per-genre readout : same pooled model, macroF1 computed within
    each genre's rows (to compare against per-genre training)
  - per-genre baseline is in results/selected_scc.csv (base+eng)

Reuses build_full / build_models / run_cv-style loop from train_models_full.
Writes results/pooled_scc.csv.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_full, build_models, BASE, ENG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "pooled_scc.csv")

GENRES = ["art", "fashion", "scenery"]
METHODS = ["ICI", "MIR"]
THRESHOLDS = ["0.05", "0.1"]
FEATS = BASE + ENG + ["genre_art", "genre_fashion"]
N_SPLITS, N_REPEATS = 5, 5


def clone_model(t):
    from sklearn.base import clone
    return clone(t)


def fit_weighted(model, model_name, Xtr, ytr):
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    wd = {0: w[0], 1: w[1]}
    if model_name == "CatBoost":
        model.set_params(class_weights=[wd[0], wd[1]])
    elif model_name in ("RandomForest", "LightGBM"):
        model.set_params(class_weight=wd)
    elif model_name in ("LogisticRegression", "SVM_RBF"):
        model.set_params(clf__class_weight=wd)
    if model_name == "XGBoost":
        model.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        model.fit(Xtr, ytr)
    return model


def build_pooled(method, thresh, feat_cache):
    frames = []
    for g in GENRES:
        if g not in feat_cache:
            feat_cache[g] = build_full(g)[0]
        fdf = feat_cache[g]
        lp = os.path.join(LABEL_DIR, g, f"label_{g}_SCC_{method}_t{thresh}.csv")
        lab = pd.read_csv(lp)
        mg = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
        mg["genre_name"] = g
        mg["genre_art"] = int(g == "art")
        mg["genre_fashion"] = int(g == "fashion")
        frames.append(mg)
    return pd.concat(frames, ignore_index=True)


def main():
    feat_cache = {}
    le = LabelEncoder().fit(["A", "notA"])
    rows = []

    for method in METHODS:
        for thresh in THRESHOLDS:
            pool = build_pooled(method, thresh, feat_cache)
            X = pool[FEATS].to_numpy(float)
            y = le.transform(np.where(pool["label"].to_numpy() == "A", "A", "notA"))
            genre_arr = pool["genre_name"].to_numpy()
            nA = int((y == le.transform(["A"])[0]).sum())

            for mname, tmpl in build_models().items():
                pooled_macro = []
                per_genre_macro = {g: [] for g in GENRES}
                for rep in range(N_REPEATS):
                    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep)
                    for tr, te in skf.split(X, y):
                        model = fit_weighted(clone_model(tmpl), mname, X[tr], y[tr])
                        pred = model.predict(X[te])
                        pooled_macro.append(
                            f1_score(y[te], pred, average="macro", zero_division=0))
                        gte = genre_arr[te]
                        for g in GENRES:
                            gm = gte == g
                            if gm.sum() > 0:
                                per_genre_macro[g].append(
                                    f1_score(y[te][gm], pred[gm],
                                             average="macro", zero_division=0))
                row = {"method": method, "threshold": thresh, "n_A": nA,
                       "n_total": len(y), "model": mname,
                       "pooled_macro_f1": np.mean(pooled_macro)}
                for g in GENRES:
                    row[f"macro_f1_{g}"] = np.mean(per_genre_macro[g])
                rows.append(row)
            print(f"done SCC {method} t{thresh}  (pooled A={nA}/{len(y)})")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")

    print("\n=== pooled+genre macroF1, best model per (method,threshold) ===")
    best = df.groupby(["method", "threshold"])["pooled_macro_f1"].max()
    print(best.round(3).to_string())
    print(f"\nmean best-per-combo (pooled): {best.mean():.3f}")
    print("\n=== best model overall (mean pooled macroF1 over 4 combos) ===")
    print(df.groupby("model")["pooled_macro_f1"].mean().sort_values(
        ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()

"""
Empirical SMOTE test on SCC (A vs B+C), base+eng champion features.

Compares 3 imbalance strategies, best-model-per-file macroF1:
  class_weight  : champion (balanced weights, no resampling)   -> ~0.574
  smote         : SMOTE on TRAIN fold only, no class weight
  smote+weight  : SMOTE on train fold AND balanced class weight

SMOTE fabricates synthetic minority points by interpolating between a
minority sample and its k nearest minority neighbors. Applied inside the
train fold only (never touches test) to avoid leakage. k_neighbors is
clamped to (min_class_count - 1) so tiny-minority files (A=11) don't error.

Uses variants of the 6 models. Writes results/smote_scc.csv.
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_eng, BASE, ENG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "smote_scc.csv")
FEATS = BASE + ENG
N_SPLITS, N_REPEATS = 5, 5


def models_plain():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
        "LogisticRegression": Pipeline([("s", StandardScaler()),
            ("c", LogisticRegression(max_iter=5000, random_state=42))]),
        "SVM_RBF": Pipeline([("s", StandardScaler()),
            ("c", SVC(kernel="rbf", random_state=42))]),
        "LightGBM": LGBMClassifier(verbose=-1, random_state=42),
        "CatBoost": CatBoostClassifier(verbose=False, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    }


def set_weight(model, name, ytr):
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    wd = {0: w[0], 1: w[1]}
    if name == "CatBoost":
        model.set_params(class_weights=[wd[0], wd[1]])
    elif name in ("RandomForest", "LightGBM"):
        model.set_params(class_weight=wd)
    elif name in ("LogisticRegression", "SVM_RBF"):
        model.set_params(c__class_weight=wd)


def fit_model(model, name, Xtr, ytr, weighted):
    if weighted:
        set_weight(model, name, ytr)
    if name == "XGBoost" and weighted:
        model.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        model.fit(Xtr, ytr)


def clone_model(t):
    from sklearn.base import clone
    return clone(t)


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def run(strategy, X, y, name, tmpl):
    macro = []
    for rep in range(N_REPEATS):
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep)
        for tr, te in skf.split(X, y):
            Xtr, ytr = X[tr], y[tr]
            if strategy in ("smote", "smote+weight"):
                nmin = int(min(np.bincount(ytr)))
                k = min(5, nmin - 1)
                if k >= 1:
                    Xtr, ytr = SMOTE(k_neighbors=k, random_state=rep).fit_resample(Xtr, ytr)
            weighted = strategy in ("class_weight", "smote+weight")
            model = clone_model(tmpl)
            fit_model(model, name, Xtr, ytr, weighted)
            macro.append(f1_score(y[te], model.predict(X[te]),
                                  average="macro", zero_division=0))
    return np.mean(macro)


def main():
    cache = {}
    le = LabelEncoder().fit(["A", "notA"])
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC"]
    strategies = ["class_weight", "smote", "smote+weight"]
    rows = []

    for lp in files:
        g, me, mo, th = parse(lp)
        if g not in cache:
            cache[g] = build_eng(g)
        mg = pd.read_csv(lp).merge(cache[g], left_on="uid", right_on="user_id", how="inner")
        X = mg[FEATS].to_numpy(float)
        y = le.transform(np.where(mg["label"].to_numpy() == "A", "A", "notA"))
        for strat in strategies:
            for name, tmpl in models_plain().items():
                mf = run(strat, X, y, name, tmpl)
                rows.append({"genre": g, "method": mo, "threshold": th,
                             "strategy": strat, "model": name, "macro_f1": mf})
        print(f"done {g} SCC {mo} t{th}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")
    print("\n=== SCC best-model-per-file macroF1, mean over 12 files ===")
    for s in strategies:
        sub = df[df.strategy == s]
        best = sub.groupby(["genre", "method", "threshold"])["macro_f1"].max()
        print(f"  {s:14s}: {best.mean():.3f}")
    print("\n=== per strategy, mean over all models (honest) ===")
    for s in strategies:
        print(f"  {s:14s}: {df[df.strategy==s]['macro_f1'].mean():.3f}")


if __name__ == "__main__":
    main()

"""
SCC-only REGRESSION on continuous PG, then threshold -> A/notA.

Motivation: the A/notA label is just 1[PG > t]. Binning PG before training
throws away the magnitude signal and manufactures the class imbalance.
Instead regress the continuous PG (base+eng features), then apply the file's
threshold t at inference to derive the binary label. Training sees the full
signal; no class weighting needed.

PG is identical across the two thresholds of a given method, so the regressor
is trained once per (genre, method); the derived-classification is evaluated
at each threshold. Folds are StratifiedKFold on that threshold's binary label
so the comparison to the classification runs is apples-to-apples.

Regressors mirror the 6 classifier families:
  RandomForestRegressor, LinearRegression(+scale), SVR(+scale),
  LGBMRegressor, CatBoostRegressor, XGBRegressor

Reports per (genre, method, threshold, model):
  macro_f1 (derived)  |  spearman(PG_hat, PG)  |  MAE(PG)
Writes results/regression_scc.csv and prints a head-to-head vs the
classification champion (results/selected_scc.csv, base+eng).
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_full, BASE, ENG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "regression_scc.csv")
FEATS = BASE + ENG
N_SPLITS, N_REPEATS = 5, 5


def build_regressors():
    return {
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42),
        "LinearRegression": Pipeline([("scale", StandardScaler()),
                                      ("reg", LinearRegression())]),
        "SVR_RBF": Pipeline([("scale", StandardScaler()),
                             ("reg", SVR(kernel="rbf"))]),
        "LightGBM": LGBMRegressor(verbose=-1, random_state=42),
        "CatBoost": CatBoostRegressor(verbose=False, random_state=42),
        "XGBoost": XGBRegressor(random_state=42),
    }


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def clone_model(t):
    from sklearn.base import clone
    return clone(t)


def main():
    cache = {}
    rows = []
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC"]

    for lp in files:
        g, me, mo, th = parse(lp)
        t = float(th)
        if g not in cache:
            cache[g] = build_full(g)[0]
        fdf = cache[g]
        lab = pd.read_csv(lp)
        mg = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
        X = mg[FEATS].to_numpy(float)
        pg = mg["PG"].to_numpy(float)
        ybin = (pg > t).astype(int)          # 1 = A
        nA = int(ybin.sum())

        for mname, tmpl in build_regressors().items():
            macro, sp, mae = [], [], []
            for rep in range(N_REPEATS):
                skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep)
                for tr, te in skf.split(X, ybin):
                    reg = clone_model(tmpl).fit(X[tr], pg[tr])
                    ph = reg.predict(X[te])
                    pred_bin = (ph > t).astype(int)
                    macro.append(f1_score(ybin[te], pred_bin, average="macro",
                                          zero_division=0))
                    sp.append(spearmanr(ph, pg[te]).correlation)
                    mae.append(mean_absolute_error(pg[te], ph))
            rows.append({"genre": g, "method": mo, "threshold": th, "n_A": nA,
                         "model": mname, "macro_f1": np.nanmean(macro),
                         "spearman": np.nanmean(sp), "mae": np.nanmean(mae)})
        print(f"done {g} SCC {mo} t{th} (A={nA})")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")

    # head-to-head vs classification champion
    clf = pd.read_csv(os.path.join(ROOT, "results", "selected_scc.csv"))
    clf = clf[clf.candidate == "base+eng"]
    clf["threshold"] = clf["threshold"].astype(float)
    clf_best = clf.groupby(["genre", "method", "threshold"])["macro_f1_mean"].max()
    reg_best = df.groupby(["genre", "method", "threshold"])["macro_f1"].max()

    print("\n=== derived-macroF1: classification vs regression (best model/file) ===")
    print(f"{'file':22s} {'clf':>6s} {'reg':>6s} {'delta':>6s}")
    deltas = []
    for k in reg_best.index:
        c = clf_best.get(k, np.nan); r = reg_best[k]
        deltas.append(r - c)
        g, me, th = k
        print(f"{g}_{me}_t{th}".ljust(22) + f" {c:6.3f} {r:6.3f} {r-c:+6.3f}")
    print(f"\nmean classification: {clf_best.mean():.3f}")
    print(f"mean regression    : {reg_best.mean():.3f}  ({np.nanmean(deltas):+.3f})")
    print(f"files reg wins: {sum(1 for d in deltas if d > 0)}/{len(deltas)}")

    print("\n=== regression quality: mean Spearman(PG_hat,PG) per model ===")
    print(df.groupby("model")["spearman"].mean().sort_values(
        ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()

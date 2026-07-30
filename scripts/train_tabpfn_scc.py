"""
TabPFN vs RandomForest champion on SCC (A vs B+C), base+eng features.

TabPFN is a transformer pretrained on synthetic tabular tasks; it does no
gradient training on our data — one forward pass performs in-context Bayesian
inference. Built for small n (<1000), so it's the only neural model with a
plausible shot at n=129. Runs on the GPU (real forward pass, unlike the tree
fits). No class-weight hook — imbalance is handled implicitly.

Compares, per SCC file, best-model-per-file macro-F1:
  RandomForest (balanced weights)  vs  TabPFN
Same repeated stratified 5-fold CV. Writes results/tabpfn_scc.csv.
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_eng, BASE, ENG  # noqa: E402
from tabpfn import TabPFNClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "tabpfn_scc.csv")
FEATS = BASE + ENG
N_SPLITS, N_REPEATS = 5, 5
DEVICE = "cuda"


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def rf_cv(X, y):
    macro = []
    for rep in range(N_REPEATS):
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y):
            w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr])
            m = RandomForestClassifier(n_estimators=300, class_weight={0: w[0], 1: w[1]},
                                       random_state=42).fit(X[tr], y[tr])
            macro.append(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))
    return np.mean(macro)


def tabpfn_cv(X, y):
    macro = []
    for rep in range(N_REPEATS):
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y):
            clf = TabPFNClassifier(device=DEVICE, random_state=42)
            clf.fit(X[tr], y[tr])
            macro.append(f1_score(y[te], clf.predict(X[te]),
                                  average="macro", zero_division=0))
    return np.mean(macro)


def main():
    cache = {}
    le = LabelEncoder().fit(["A", "notA"])
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC"]
    rows = []
    for lp in files:
        g, me, mo, th = parse(lp)
        if g not in cache:
            cache[g] = build_eng(g)
        mg = pd.read_csv(lp).merge(cache[g], left_on="uid", right_on="user_id", how="inner")
        X = mg[FEATS].to_numpy(float)
        y = le.transform(np.where(mg["label"].to_numpy() == "A", "A", "notA"))
        rf = rf_cv(X, y)
        tp = tabpfn_cv(X, y)
        rows.append({"genre": g, "method": mo, "threshold": th, "n_A": int(y.sum()),
                     "RandomForest": rf, "TabPFN": tp})
        print(f"{g:8s} SCC {mo} t{th}  RF={rf:.3f}  TabPFN={tp:.3f}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")
    print(f"\nmean over 12 SCC files:  RF={df['RandomForest'].mean():.3f}  "
          f"TabPFN={df['TabPFN'].mean():.3f}  ({df['TabPFN'].mean()-df['RandomForest'].mean():+.3f})")
    print(f"TabPFN wins: {(df['TabPFN']>df['RandomForest']).sum()}/12")


if __name__ == "__main__":
    main()

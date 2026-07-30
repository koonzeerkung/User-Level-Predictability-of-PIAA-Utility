"""
SCC-only feature-set comparison (A vs B+C binary).

Per user preference: focus on the 12 SCC label files, ignore CCC.

The 60-feature raw dump (train_models_full.py) hurt vs the 17-feature
base+eng champion — driven by the 22 low-value `user` demographic/survey
features (RF importance 0.77%/feat). But `emo` (XPASS emotion aggregates)
ranked strong (9 of top-20 features). This script tests curated sets that
keep the useful groups and drop the noisy `user` group, on SCC files only.

Reuses build_full / build_models / run_cv from train_models_full.
Writes results/selected_scc.csv.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_full, build_models, run_cv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "selected_scc.csv")

CANDIDATES = {
    "base+eng": ("base", "eng"),
    "base+eng+emo": ("base", "eng", "emo"),
    "base+eng+emo+qip": ("base", "eng", "emo", "qip"),
    "eng+emo": ("eng", "emo"),
    "all60": ("base", "eng", "user", "emo", "qip"),
}


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def main():
    cache = {}
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC"]           # SCC only
    print(f"SCC files: {len(files)}")
    le = LabelEncoder().fit(["A", "notA"])
    rows = []

    for lp in files:
        g, me, mo, th = parse(lp)
        if g not in cache:
            cache[g] = build_full(g)
        fdf, groups = cache[g]
        lab = pd.read_csv(lp)
        mg = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
        y = le.transform(np.where(mg["label"].to_numpy() == "A", "A", "notA"))
        nA = int((y == le.transform(["A"])[0]).sum())

        for cname, gkeys in CANDIDATES.items():
            cols = [c for k in gkeys for c in groups[k]]
            X = mg[cols].to_numpy(float)
            for mname, tmpl in build_models().items():
                mf, sf, fa, fn = run_cv(X, y, mname, tmpl)
                rows.append({"genre": g, "method": mo, "threshold": th,
                             "candidate": cname, "n_features": len(cols),
                             "model": mname, "macro_f1_mean": mf,
                             "f1_A": fa, "f1_notA": fn})
        print(f"done {g} SCC {mo} t{th} (A={nA})")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")

    print("\n=== SCC: mean over 6 models (honest) ===")
    for c in CANDIDATES:
        print(f"  {c:18s}: {df[df.candidate==c]['macro_f1_mean'].mean():.3f}")
    print("\n=== SCC: best model per file, mean over 12 files ===")
    for c in CANDIDATES:
        best = df[df.candidate == c].groupby(
            ["genre", "method", "threshold"])["macro_f1_mean"].max()
        print(f"  {c:18s}: {best.mean():.3f}")


if __name__ == "__main__":
    main()

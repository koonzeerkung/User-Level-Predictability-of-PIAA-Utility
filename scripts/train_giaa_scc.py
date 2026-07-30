"""
Does adding giaa_srocc/giaa_ccc (tier1_features.csv, currently unused by any
production feature set) to base+eng move macro-F1?

SCC-only, A-vs-(B+C) binary framing (matches train_selected_scc.py), same 6
models (RF, LogReg, SVM_RBF, LightGBM, CatBoost, XGBoost) via
train_models_full.build_models/run_cv, same repeated stratified 5x5 CV.

Writes results/giaa_scc.csv. Candidate = base+eng+giaa (19 feat) vs the
base+eng (17 feat) baseline already in results/selected_scc.csv.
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
FEATURE_DIR = os.path.join(ROOT, "feature")
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "giaa_scc.csv")

GIAA_COLS = ["giaa_srocc", "giaa_ccc"]


def build_full_giaa(genre):
    df, groups = build_full(genre)
    tier1 = pd.read_csv(os.path.join(FEATURE_DIR, genre, "tier1_features.csv"))
    df = df.merge(tier1[["user_id"] + GIAA_COLS], on="user_id", how="left")
    groups["giaa"] = GIAA_COLS
    return df, groups


CANDIDATES = {
    "base+eng": ("base", "eng"),
    "base+eng+giaa": ("base", "eng", "giaa"),
}


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def main():
    cache = {}
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC"]
    print(f"SCC files: {len(files)}")
    le = LabelEncoder().fit(["A", "notA"])
    rows = []

    for lp in files:
        g, me, mo, th = parse(lp)
        if g not in cache:
            cache[g] = build_full_giaa(g)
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
                             "model": mname, "macro_f1_mean": mf, "macro_f1_std": sf,
                             "f1_A": fa, "f1_notA": fn})
        print(f"done {g} SCC {mo} t{th} (A={nA})")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")

    print("\n=== SCC: mean over 6 models (honest) ===")
    for c in CANDIDATES:
        print(f"  {c:16s}: {df[df.candidate==c]['macro_f1_mean'].mean():.4f}")

    print("\n=== SCC: best model per file, mean over 12 files ===")
    best_by_cand = {}
    for c in CANDIDATES:
        best = df[df.candidate == c].groupby(
            ["genre", "method", "threshold"])["macro_f1_mean"].max()
        best_by_cand[c] = best
        print(f"  {c:16s}: {best.mean():.4f}")

    # paired per-file delta (base+eng+giaa vs base+eng), same 12 files
    delta = (best_by_cand["base+eng+giaa"] - best_by_cand["base+eng"])
    wins = int((delta > 0).sum())
    print(f"\nbase+eng+giaa vs base+eng: mean delta={delta.mean():+.4f}, "
          f"wins={wins}/{len(delta)} files")
    print(delta.to_string())


if __name__ == "__main__":
    main()

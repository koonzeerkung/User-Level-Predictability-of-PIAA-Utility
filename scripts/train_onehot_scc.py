"""
Test the XVISS-paper user representation on OUR task (SCC, A vs B+C).

Paper (MainPaper.md L419-426) one-hot-encodes user attributes into a ~114-dim
vector and feeds it to a DEEP PIAA interaction module (predicting aesthetic
scores from 87k ratings). We instead ask: does that one-hot user vector help
predict personalization GAIN (A/notA) on 129 tabular users?

Builds the paper-style one-hot user vector:
  Q1-Q10 personality   : 7-dim one-hot each -> 70
  domain interest (3)  : 7-dim one-hot each -> 21
  age bins (5)         : <=27,28-37,38-47,48-56,57-66
  gender (3), edu (~7), nationality (3)
Tests 3 feature sets on SCC, best-model-per-file macroF1 vs champion (0.574):
  onehot_only | base+eng+onehot | base+eng (champion, for reference)
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_eng, build_models, run_cv, BASE, ENG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
XPASS = os.path.join(ROOT, "feature", "xpass")
OUT = os.path.join(ROOT, "results", "onehot_scc.csv")


def onehot_col(s, levels):
    return pd.DataFrame({f"{s.name}_{lv}": (s == lv).astype(int) for lv in levels})


def build_onehot_users():
    u = pd.read_csv(os.path.join(XPASS, "users.csv"))
    parts = [u[["user_id"]].reset_index(drop=True)]
    # Q1-Q10 and domain interest: 0-6 -> 7-dim one-hot
    for c in [f"Q{i}" for i in range(1, 11)] + ["art_interest", "fashion_interest",
                                               "photoVideo_interest"]:
        parts.append(onehot_col(u[c], list(range(7))))
    # age bins (paper's 5 bins)
    bins = [-np.inf, 27, 37, 47, 56, np.inf]
    age_b = pd.cut(u["age"], bins=bins, labels=["a1", "a2", "a3", "a4", "a5"])
    parts.append(pd.get_dummies(age_b, prefix="age").astype(int).reset_index(drop=True))
    # gender, edu, nationality standard one-hot
    for c in ["gender", "edu", "nationality"]:
        parts.append(pd.get_dummies(u[c], prefix=c).astype(int).reset_index(drop=True))
    df = pd.concat(parts, axis=1)
    cols = [c for c in df.columns if c != "user_id"]
    return df, cols


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def main():
    oh_df, OH = build_onehot_users()
    print(f"one-hot user vector dim: {len(OH)}")
    cache = {}
    le = LabelEncoder().fit(["A", "notA"])
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC"]
    SETS = {"onehot_only": OH, "base+eng+onehot": None, "base+eng": BASE + ENG}
    rows = []

    for lp in files:
        g, me, mo, th = parse(lp)
        if g not in cache:
            cache[g] = build_eng(g)          # base+eng only, no user-group collision
        fdf = cache[g].merge(oh_df, on="user_id", how="left")
        fdf[OH] = fdf[OH].fillna(0)
        lab = pd.read_csv(lp)
        mg = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
        y = le.transform(np.where(mg["label"].to_numpy() == "A", "A", "notA"))

        setcols = {"onehot_only": OH, "base+eng+onehot": BASE + ENG + OH,
                   "base+eng": BASE + ENG}
        for sname, cols in setcols.items():
            X = mg[cols].to_numpy(float)
            for mname, tmpl in build_models().items():
                mf = run_cv(X, y, mname, tmpl)[0]
                rows.append({"genre": g, "method": mo, "threshold": th,
                             "set": sname, "n_feat": len(cols),
                             "model": mname, "macro_f1": mf})
        print(f"done {g} SCC {mo} t{th}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")
    print("\n=== SCC best-model-per-file macroF1, mean over 12 files ===")
    for s in ["base+eng", "base+eng+onehot", "onehot_only"]:
        sub = df[df["set"] == s]
        best = sub.groupby(["genre", "method", "threshold"])["macro_f1"].max()
        print(f"  {s:18s} ({sub.n_feat.iloc[0]:3d}f): {best.mean():.3f}")


if __name__ == "__main__":
    main()

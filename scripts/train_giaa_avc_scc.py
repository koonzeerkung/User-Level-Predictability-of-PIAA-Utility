"""
A vs C framing (B dropped): does the full feature-set battery separate
"strong win" (A, PG>t) from "negligible" (C, 0<=PG<=t)?

Motivation: AC-vs-B and 3-class are directly deployable (every real user
gets an answer). A-vs-B (from train_giaa_framings_scc.py) drops B and is a
diagnostic-only ceiling measurement -- not deployable, since real users
include B. A-vs-C is the other half of that same idea: a candidate SECOND
STAGE for a cascade (stage 1 = AC-vs-B gate; stage 2, run only on users
gated into "AC", ranks strong-win vs marginal for prioritizing compute).
Also diagnostic first -- same "drops a real class" caveat applies here too,
just B instead of C -- but worth having alongside the other 3.

Reuses every feature-building function from train_giaa_framings_scc.py
unchanged (build_full, build_eng, build_typ2, build_onehot_users) so results
are directly comparable/mergeable with results/giaa_framings_scc.csv.

SCC only, t=0.05 only (matches the other 3 framings). Writes
results/giaa_avc_scc.csv (same schema as giaa_framings_scc.csv, framing
column = "A_vs_C").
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
from train_giaa_framings_scc import (  # noqa: E402
    build_full, build_eng, build_typ2, build_onehot_users,
    build_models, run_cv, run_cv_smote, BASE, ENG, SET_B, GENRES,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "giaa_avc_scc.csv")

THRESH_ALLOWED = {"0.05"}


def framing_A_vs_C(df):
    d = df[df["label"] != "B"].reset_index(drop=True)
    return d, d["label"].to_numpy(), ["A", "C"]


def encode_y(y_arr, classes):
    le = LabelEncoder().fit(classes)
    return le.transform(y_arr), len(classes)


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def main():
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC" and parse(p)[3] in THRESH_ALLOWED]
    print(f"SCC t=0.05 files: {len(files)}")

    full_cache, eng_cache, typ2_cache = {}, {}, {}
    oh_df, OH = build_onehot_users()
    models = build_models()

    FEATURE_SET_GROUPS = {
        "base": ["base"],
        "base+eng": ["base", "eng"],
        "base+eng+emo": ["base", "eng", "emo"],
        "base+eng+emo+qip": ["base", "eng", "emo", "qip"],
        "eng+emo": ["eng", "emo"],
        "all60+giaa": ["base", "eng", "user", "emo", "qip"],
    }

    rows = []
    for lp in files:
        g, me, mo, th = parse(lp)
        if g not in full_cache:
            full_cache[g] = build_full(g)
            eng_cache[g] = build_eng(g)
            typ2_cache[g] = build_typ2(g)
        fdf, groups = full_cache[g]
        lab = pd.read_csv(lp)

        mg = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
        for fname, gkeys in FEATURE_SET_GROUPS.items():
            cols = [c for k in gkeys for c in groups[k]]
            d, y_raw, classes = framing_A_vs_C(mg)
            X = d[cols].to_numpy(dtype=float)
            y, nc = encode_y(y_raw, classes)
            for mname, tmpl in models.items():
                mf = run_cv(X, y, nc, mname, tmpl)
                rows.append({"genre": g, "method": mo, "threshold": th,
                             "framing": "A_vs_C", "feature_set": fname,
                             "n_features": len(cols), "model": mname, "macro_f1": mf})

        oh_mg = eng_cache[g].merge(oh_df, on="user_id", how="left")
        oh_mg[OH] = oh_mg[OH].fillna(0)
        oh_mg = lab.merge(oh_mg, left_on="uid", right_on="user_id", how="inner")
        for fname, cols in [("onehot_only", OH), ("base+eng+onehot", BASE + ENG + OH)]:
            d, y_raw, classes = framing_A_vs_C(oh_mg)
            X = d[cols].to_numpy(dtype=float)
            y, nc = encode_y(y_raw, classes)
            for mname, tmpl in models.items():
                mf = run_cv(X, y, nc, mname, tmpl)
                rows.append({"genre": g, "method": mo, "threshold": th,
                             "framing": "A_vs_C", "feature_set": fname,
                             "n_features": len(cols), "model": mname, "macro_f1": mf})

        typ_mg = lab.merge(typ2_cache[g], left_on="uid", right_on="user_id", how="inner")
        d, y_raw, classes = framing_A_vs_C(typ_mg)
        X = d[SET_B].to_numpy(dtype=float)
        y, nc = encode_y(y_raw, classes)
        for mname, tmpl in models.items():
            mf = run_cv(X, y, nc, mname, tmpl)
            rows.append({"genre": g, "method": mo, "threshold": th,
                         "framing": "A_vs_C", "feature_set": "base4+typ2",
                         "n_features": len(SET_B), "model": mname, "macro_f1": mf})

        FEATS = BASE + ENG
        d, y_raw, classes = framing_A_vs_C(mg)
        X = d[FEATS].to_numpy(dtype=float)
        y, nc = encode_y(y_raw, classes)
        for strat in ["class_weight", "smote", "smote+weight"]:
            for mname, tmpl in models.items():
                mf = run_cv_smote(X, y, nc, mname, tmpl, strat)
                rows.append({"genre": g, "method": mo, "threshold": th,
                             "framing": "A_vs_C", "feature_set": f"smote:{strat}",
                             "n_features": len(FEATS), "model": mname, "macro_f1": mf})

        print(f"done {g} SCC {mo} t{th}")

    # pooled+domain
    for mo in ["ICI", "MIR"]:
        frames = []
        for g in GENRES:
            fdf, groups = full_cache[g]
            lp = os.path.join(LABEL_DIR, g, f"label_{g}_SCC_{mo}_t0.05.csv")
            lab = pd.read_csv(lp)
            m = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
            m["genre_art"] = int(g == "art")
            m["genre_fashion"] = int(g == "fashion")
            frames.append(m)
        pool = pd.concat(frames, ignore_index=True)
        cols = BASE + ENG + ["genre_art", "genre_fashion"]
        d, y_raw, classes = framing_A_vs_C(pool)
        X = d[cols].to_numpy(dtype=float)
        y, nc = encode_y(y_raw, classes)
        for mname, tmpl in models.items():
            mf = run_cv(X, y, nc, mname, tmpl)
            rows.append({"genre": "pooled", "method": mo, "threshold": "0.05",
                         "framing": "A_vs_C", "feature_set": "pooled+domain",
                         "n_features": len(cols), "model": mname, "macro_f1": mf})
        print(f"done pooled SCC {mo} t0.05")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")


if __name__ == "__main__":
    main()

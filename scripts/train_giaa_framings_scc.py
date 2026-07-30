"""
Full feature-set battery re-run across 3 label framings, with base now
including giaa_srocc/giaa_ccc (via train_models_full.BASE, 8 feat).

Supersedes the single-framing (A vs B+C) reset: same feature sets, same 6
models, but now looped over 3 framings so we can compare which target
definition is easiest/most useful to predict.

Framings:
  AC_vs_B     : (A+C) vs B   -- does personalization backfire, y/n
  A_vs_B_vs_C : 3-class      -- full resolution (A/B/C)
  A_vs_B      : A vs B, C rows dropped -- strict helps-vs-hurts

(A vs B+C was already covered by the prior giaa reset run; not repeated here.)

Feature sets (per-genre unless noted), all include giaa via BASE:
  base (8), base+eng (19), base+eng+emo (32), base+eng+emo+qip (40),
  eng+emo (13), all60+giaa (62)              -- train_models_full groups
  onehot_only, base+eng+onehot               -- xpass one-hot user vector
  base4+typ2                                 -- continuous typicality (no giaa, by design)
  pooled+domain                              -- pooled 387 rows, base+eng+giaa+genre dummies
  SMOTE class_weight/smote/smote+weight      -- imbalance strategy on base+eng

6 models throughout: RandomForest, LogisticRegression, SVM_RBF, LightGBM,
CatBoost, XGBoost. SCC labels only (SCC-focus), 5x5 repeated stratified CV.

Writes results/giaa_framings_scc.csv (long format).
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
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_full, build_eng, build_models, BASE, ENG  # noqa: E402
from train_onehot_scc import build_onehot_users  # noqa: E402
from train_typ2_scc import build_typ2, BASE4, SET_B  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "giaa_framings_scc.csv")
GENRES = ["art", "fashion", "scenery"]
N_SPLITS, N_REPEATS = 5, 5


# ---------- framings ----------

def framing_AC_vs_B(df):
    y = np.where(df["label"].to_numpy() == "B", "B", "notB")
    return df, y, ["B", "notB"]


def framing_3class(df):
    return df, df["label"].to_numpy(), ["A", "B", "C"]


def framing_A_vs_B(df):
    d = df[df["label"] != "C"].reset_index(drop=True)
    return d, d["label"].to_numpy(), ["A", "B"]


FRAMINGS = {
    "AC_vs_B": framing_AC_vs_B,
    "A_vs_B_vs_C": framing_3class,
    "A_vs_B": framing_A_vs_B,
}

# All 3 framings restricted to t=0.05 only (per user request).
FRAMING_THRESH_FILTER = {
    "AC_vs_B": {"0.05"},
    "A_vs_B_vs_C": {"0.05"},
    "A_vs_B": {"0.05"},
}


def framing_allowed(framing_name, threshold):
    allowed = FRAMING_THRESH_FILTER.get(framing_name)
    return allowed is None or threshold in allowed


# ---------- generalized CV (n-class safe) ----------

def clone_model(t):
    from sklearn.base import clone
    return clone(t)


def run_cv(X, y, n_classes, model_name, tmpl):
    classes = np.arange(n_classes)
    macro = []
    for rep in range(N_REPEATS):
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep)
        for tr, te in skf.split(X, y):
            model = clone_model(tmpl)
            w = compute_class_weight("balanced", classes=classes, y=y[tr])
            wd = {c: w[i] for i, c in enumerate(classes)}
            if model_name == "CatBoost":
                model.set_params(class_weights=[wd[c] for c in classes])
            elif model_name in ("RandomForest", "LightGBM"):
                model.set_params(class_weight=wd)
            elif model_name in ("LogisticRegression", "SVM_RBF"):
                model.set_params(clf__class_weight=wd)
            if model_name == "XGBoost":
                model.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            else:
                model.fit(X[tr], y[tr])
            pred = model.predict(X[te])
            macro.append(f1_score(y[te], pred, average="macro",
                                  labels=list(classes), zero_division=0))
    return np.mean(macro)


def run_cv_smote(X, y, n_classes, model_name, tmpl, strategy):
    classes = np.arange(n_classes)
    macro = []
    for rep in range(N_REPEATS):
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep)
        for tr, te in skf.split(X, y):
            Xtr, ytr = X[tr], y[tr]
            if strategy in ("smote", "smote+weight"):
                nmin = int(min(np.bincount(ytr, minlength=n_classes)[np.bincount(ytr, minlength=n_classes) > 0]))
                k = min(5, nmin - 1)
                if k >= 1:
                    Xtr, ytr = SMOTE(k_neighbors=k, random_state=rep).fit_resample(Xtr, ytr)
            model = clone_model(tmpl)
            weighted = strategy in ("class_weight", "smote+weight")
            if weighted:
                w = compute_class_weight("balanced", classes=classes, y=ytr)
                wd = {c: w[i] for i, c in enumerate(classes)}
                if model_name == "CatBoost":
                    model.set_params(class_weights=[wd[c] for c in classes])
                elif model_name in ("RandomForest", "LightGBM"):
                    model.set_params(class_weight=wd)
                elif model_name in ("LogisticRegression", "SVM_RBF"):
                    model.set_params(clf__class_weight=wd)
            if model_name == "XGBoost" and weighted:
                model.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
            else:
                model.fit(Xtr, ytr)
            pred = model.predict(X[te])
            macro.append(f1_score(y[te], pred, average="macro",
                                  labels=list(classes), zero_division=0))
    return np.mean(macro)


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def encode_y(y_str_or_arr, classes):
    le = LabelEncoder().fit(classes)
    return le.transform(y_str_or_arr), len(classes)


def main():
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC"]
    print(f"SCC files: {len(files)}")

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

        # base + train_models_full family
        mg = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
        for fname, gkeys in FEATURE_SET_GROUPS.items():
            cols = [c for k in gkeys for c in groups[k]]
            for framing_name, framing_fn in FRAMINGS.items():
                if not framing_allowed(framing_name, th):
                    continue
                d, y_raw, classes = framing_fn(mg)
                X = d[cols].to_numpy(dtype=float)
                y, nc = encode_y(y_raw, classes)
                for mname, tmpl in models.items():
                    mf = run_cv(X, y, nc, mname, tmpl)
                    rows.append({"genre": g, "method": mo, "threshold": th,
                                 "framing": framing_name, "feature_set": fname,
                                 "n_features": len(cols), "model": mname, "macro_f1": mf})

        # onehot family
        oh_mg = eng_cache[g].merge(oh_df, on="user_id", how="left")
        oh_mg[OH] = oh_mg[OH].fillna(0)
        oh_mg = lab.merge(oh_mg, left_on="uid", right_on="user_id", how="inner")
        for fname, cols in [("onehot_only", OH), ("base+eng+onehot", BASE + ENG + OH)]:
            for framing_name, framing_fn in FRAMINGS.items():
                if not framing_allowed(framing_name, th):
                    continue
                d, y_raw, classes = framing_fn(oh_mg)
                X = d[cols].to_numpy(dtype=float)
                y, nc = encode_y(y_raw, classes)
                for mname, tmpl in models.items():
                    mf = run_cv(X, y, nc, mname, tmpl)
                    rows.append({"genre": g, "method": mo, "threshold": th,
                                 "framing": framing_name, "feature_set": fname,
                                 "n_features": len(cols), "model": mname, "macro_f1": mf})

        # typ2 family (base4+typ2, no giaa by design -- isolates typicality-encoding effect)
        typ_mg = lab.merge(typ2_cache[g], left_on="uid", right_on="user_id", how="inner")
        for framing_name, framing_fn in FRAMINGS.items():
            if not framing_allowed(framing_name, th):
                continue
            d, y_raw, classes = framing_fn(typ_mg)
            X = d[SET_B].to_numpy(dtype=float)
            y, nc = encode_y(y_raw, classes)
            for mname, tmpl in models.items():
                mf = run_cv(X, y, nc, mname, tmpl)
                rows.append({"genre": g, "method": mo, "threshold": th,
                             "framing": framing_name, "feature_set": "base4+typ2",
                             "n_features": len(SET_B), "model": mname, "macro_f1": mf})

        # SMOTE family (base+eng, 3 strategies)
        FEATS = BASE + ENG
        for framing_name, framing_fn in FRAMINGS.items():
            if not framing_allowed(framing_name, th):
                continue
            d, y_raw, classes = framing_fn(mg)
            X = d[FEATS].to_numpy(dtype=float)
            y, nc = encode_y(y_raw, classes)
            for strat in ["class_weight", "smote", "smote+weight"]:
                for mname, tmpl in models.items():
                    mf = run_cv_smote(X, y, nc, mname, tmpl, strat)
                    rows.append({"genre": g, "method": mo, "threshold": th,
                                 "framing": framing_name, "feature_set": f"smote:{strat}",
                                 "n_features": len(FEATS), "model": mname, "macro_f1": mf})

        print(f"done {g} SCC {mo} t{th}")

    # pooled+domain (pool 3 genres per method/threshold combo, 4 combos)
    for mo in ["ICI", "MIR"]:
        for th in ["0.05", "0.1"]:
            frames = []
            for g in GENRES:
                fdf, groups = full_cache[g]
                lp = os.path.join(LABEL_DIR, g, f"label_{g}_SCC_{mo}_t{th}.csv")
                lab = pd.read_csv(lp)
                m = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
                m["genre_art"] = int(g == "art")
                m["genre_fashion"] = int(g == "fashion")
                frames.append(m)
            pool = pd.concat(frames, ignore_index=True)
            cols = BASE + ENG + ["genre_art", "genre_fashion"]
            for framing_name, framing_fn in FRAMINGS.items():
                if not framing_allowed(framing_name, th):
                    continue
                d, y_raw, classes = framing_fn(pool)
                X = d[cols].to_numpy(dtype=float)
                y, nc = encode_y(y_raw, classes)
                for mname, tmpl in models.items():
                    mf = run_cv(X, y, nc, mname, tmpl)
                    rows.append({"genre": "pooled", "method": mo, "threshold": th,
                                 "framing": framing_name, "feature_set": "pooled+domain",
                                 "n_features": len(cols), "model": mname, "macro_f1": mf})
            print(f"done pooled SCC {mo} t{th}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")

    print("\n=== best model per (framing, feature_set), mean over files ===")
    per_genre = df[df.genre != "pooled"]
    best = per_genre.groupby(["framing", "feature_set", "genre", "method", "threshold"])["macro_f1"].max()
    summary = best.groupby(["framing", "feature_set"]).mean().unstack("framing")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()

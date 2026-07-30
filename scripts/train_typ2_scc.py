"""
Replace the binary typicality (counts of |score-mean|<=sd) with continuous,
leave-one-out, magnitude-aware typicality features, and re-test on SCC.

Weaknesses of the old 0/1 rule fixed here:
  - magnitude kept (continuous z, not thresholded)
  - leave-one-out crowd mean/sd (exclude the user's own rating -> no self bias)
  - percentile typicality (rank-based, no normality assumption; ratings are
    bounded 0-6 ordinal and skewed)
  - soft typicality = two-sided p-value under the LOO z (continuous [0,1])
  - rates/means instead of raw counts (decoupled from n_ratings)

Feature sets compared (SCC, A vs B+C, same 6 models, same CV):
  base+eng      : champion (old binary typicality)         -> ref
  base4+typ2    : consistency+early (4) + new typicality block

Writes results/typ2_scc.csv.
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_eng, build_models, run_cv, BASE, ENG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(ROOT, "feature")
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "typ2_scc.csv")

BASE4 = ["consistency_mae", "consistency_n_pairs",
         "early_divergence_mae", "early_n_items"]
TYP2 = ["n_ratings", "rating_mean", "rating_std",
        "loo_dev_abs_mean", "loo_dev_signed_mean",
        "loo_z_abs_mean", "loo_z_std",
        "soft_typ_mean", "soft_typ_std", "pctl_typ_mean",
        "pic_sd_mean", "pic_nusers_mean", "user_crowd_corr"]
SET_B = BASE4 + TYP2                       # 17 features, matches base+eng count


def build_typ2(genre):
    b = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_behavioral.csv"))
    t = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_user_typicality.csv"))

    # per-image aggregate stats from the ratings themselves (for LOO + percentile)
    g = t.groupby("sample_id")["score"]
    img = pd.DataFrame({"n": g.transform("size"),
                        "ssum": g.transform("sum"),
                        "ssq": g.transform(lambda s: (s * s).sum()),
                        "rank": g.rank(method="average")})
    t = pd.concat([t, img], axis=1)

    n, s, sc, ssq = t["n"], t["ssum"], t["score"], t["ssq"]
    denom = (n - 1).clip(lower=1)
    loo_mean = (s - sc) / denom
    loo_var = ((ssq - sc * sc) / denom) - loo_mean ** 2
    loo_sd = np.sqrt(loo_var.clip(lower=0))
    t["loo_mean"] = loo_mean
    t["loo_dev_signed"] = sc - loo_mean
    t["loo_dev_abs"] = t["loo_dev_signed"].abs()
    safe_sd = loo_sd.replace(0, np.nan)
    t["loo_z"] = t["loo_dev_signed"] / safe_sd
    # soft typicality: two-sided p-value under LOO z (1 = at mean, ->0 far)
    t["soft_typ"] = 2 * (1 - norm.cdf(t["loo_z"].abs().fillna(0)))
    # percentile typicality: 1 - 2|rank_frac - 0.5|  (1 = median, 0 = extreme)
    rank_frac = (t["rank"] - 0.5) / n
    t["pctl_typ"] = 1 - 2 * (rank_frac - 0.5).abs()

    def pu(grp):
        corr = (grp["score"].corr(grp["loo_mean"], method="spearman")
                if grp["score"].nunique() > 1 and grp["loo_mean"].nunique() > 1 else 0.0)
        return pd.Series({
            "n_ratings": len(grp),
            "rating_mean": grp["score"].mean(),
            "rating_std": grp["score"].std(ddof=0),
            "loo_dev_abs_mean": grp["loo_dev_abs"].mean(),
            "loo_dev_signed_mean": grp["loo_dev_signed"].mean(),
            "loo_z_abs_mean": grp["loo_z"].abs().mean(),
            "loo_z_std": grp["loo_z"].std(ddof=0),
            "soft_typ_mean": grp["soft_typ"].mean(),
            "soft_typ_std": grp["soft_typ"].std(ddof=0),
            "pctl_typ_mean": grp["pctl_typ"].mean(),
            "pic_sd_mean": grp["loo_mean"].groupby(grp["sample_id"]).first().pipe(lambda _: np.nan),
            "user_crowd_corr": corr if pd.notna(corr) else 0.0,
        })

    agg = t.groupby("user_id").apply(pu, include_groups=False).reset_index()
    # image context means from picture_stats-equivalent (crowd sd & size)
    p = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_picture_stats.csv"))
    ctx = t.merge(p[["sample_id", "sd", "n_users"]], on="sample_id", how="left")
    ctxu = ctx.groupby("user_id").agg(pic_sd_mean=("sd", "mean"),
                                      pic_nusers_mean=("n_users", "mean")).reset_index()
    agg = agg.drop(columns=["pic_sd_mean"]).merge(ctxu, on="user_id", how="left")

    out = b[["user_id"] + BASE4].merge(agg, on="user_id", how="left")
    out[SET_B] = out[SET_B].fillna(0.0)
    return out[["user_id"] + SET_B]


def parse(p):
    n = os.path.basename(p).replace("label_", "").replace(".csv", "")
    g, me, mo, tt = n.split("_")
    return g, me, mo, tt.replace("t", "")


def main():
    engc, typc = {}, {}
    le = LabelEncoder().fit(["A", "notA"])
    files = [p for p in sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))
             if parse(p)[1] == "SCC"]
    rows = []
    for lp in files:
        g, me, mo, th = parse(lp)
        if g not in engc:
            engc[g] = build_eng(g)
            typc[g] = build_typ2(g)
        lab = pd.read_csv(lp)
        for setname, fdf, cols in [("base+eng", engc[g], BASE + ENG),
                                   ("base4+typ2", typc[g], SET_B)]:
            mg = lab.merge(fdf, left_on="uid", right_on="user_id", how="inner")
            X = mg[cols].to_numpy(float)
            y = le.transform(np.where(mg["label"].to_numpy() == "A", "A", "notA"))
            for mname, tmpl in build_models().items():
                mf = run_cv(X, y, mname, tmpl)[0]
                rows.append({"genre": g, "method": mo, "threshold": th,
                             "set": setname, "model": mname, "macro_f1": mf})
        print(f"done {g} SCC {mo} t{th}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT}")
    print("\n=== SCC best-model-per-file macroF1, mean over 12 files ===")
    for s in ["base+eng", "base4+typ2"]:
        sub = df[df["set"] == s]
        best = sub.groupby(["genre", "method", "threshold"])["macro_f1"].max()
        print(f"  {s:12s}: {best.mean():.3f}")
    print("\n=== per model, mean over 12 files ===")
    piv = df.groupby(["model", "set"])["macro_f1"].mean().unstack("set")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()

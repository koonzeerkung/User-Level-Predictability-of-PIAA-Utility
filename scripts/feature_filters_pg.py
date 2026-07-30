"""
Model-agnostic pre-screening: which features actually track personalization
utility (PG), before any classifier sees them.

Two filters, both cheap and label-shape-agnostic:
  1. Spearman corr(feature, PG)      -- monotonic relationship to the
                                         continuous target (no threshold cut)
  2. One-way ANOVA F(feature ~ A/B/C) -- catches non-monotonic splits
                                          correlation would miss

Candidate pool: base(6) + eng(11) + tier1's unique columns not already in
base (giaa_srocc, giaa_ccc, typicality_rate, retest_reliability,
retest_n_pairs) = 22 features. PG and label both come from SCC/ICI/t0.1,
pooled across genres (387 rows). BH-FDR correction applied across the whole
battery since we're testing 22 features at once.
"""

import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENRES = ["art", "fashion", "scenery"]
METRIC, METHOD, THRESH = "SCC", "ICI", "0.1"

BASE_COLS = [
    "consistency_mae", "consistency_n_pairs",
    "early_divergence_mae", "early_n_items",
    "typicality_1", "typicality_0",
]
ENG_COLS = [
    "n_ratings", "rating_mean", "rating_std",
    "dev_abs_mean", "dev_signed_mean", "z_abs_mean", "z_std",
    "pic_sd_mean", "pic_nusers_mean", "conformity_rate", "user_crowd_corr",
]
TIER1_EXTRA = ["giaa_srocc", "giaa_ccc", "typicality_rate", "retest_reliability", "retest_n_pairs"]

ALL_COLS = BASE_COLS + ENG_COLS + TIER1_EXTRA


def load_pooled():
    frames = []
    for g in GENRES:
        beh = pd.read_csv(os.path.join(ROOT, "feature", g, f"{g}_behavioral.csv"))
        ceng = pd.read_csv(os.path.join(ROOT, f"{g}_c_features.csv.bak"))
        tier1 = pd.read_csv(os.path.join(ROOT, "feature", g, "tier1_features.csv"))
        lbl = pd.read_csv(
            os.path.join(ROOT, "label", g, f"label_{g}_{METRIC}_{METHOD}_t{THRESH}.csv")
        )
        m = beh.merge(ceng, on="user_id", suffixes=("", "_eng"))
        m = m.merge(tier1, on="user_id", suffixes=("", "_t1"))
        m = m.merge(lbl, left_on="user_id", right_on="uid", how="inner")
        m["genre_name"] = g
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def main():
    df = load_pooled()
    pg = df["PG"].to_numpy(dtype=float)
    label = df["label"].to_numpy()

    rows = []
    for col in ALL_COLS:
        x = df[col].to_numpy(dtype=float)
        r, p_corr = stats.spearmanr(x, pg)

        groups = [x[label == c] for c in ["A", "B", "C"]]
        f_stat, p_anova = stats.f_oneway(*groups)

        rows.append({
            "feature": col,
            "source": "base" if col in BASE_COLS else ("eng" if col in ENG_COLS else "tier1"),
            "spearman_r_vs_PG": r,
            "spearman_p": p_corr,
            "anova_F_vs_label": f_stat,
            "anova_p": p_anova,
        })

    res = pd.DataFrame(rows)
    res["spearman_p_fdr"] = multipletests(res["spearman_p"], method="fdr_bh")[1]
    res["anova_p_fdr"] = multipletests(res["anova_p"], method="fdr_bh")[1]
    res["abs_r"] = res["spearman_r_vs_PG"].abs()
    res = res.sort_values("abs_r", ascending=False).drop(columns="abs_r")

    out_csv = os.path.join(ROOT, "results", "feature_filters_pg.csv")
    res.to_csv(out_csv, index=False)

    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(res.to_string(index=False))
    print(f"\nsaved {out_csv}  (n={len(df)} pooled rows, PG/label = SCC/{METHOD}/t{THRESH})")


if __name__ == "__main__":
    main()

"""Paired significance tests for the A-vs-B (C dropped) SCC experiments.

The 12 SCC label files are the SAME 12 files in every experiment, so per-file
scores are paired and a signed-rank test is the right tool -- no retraining
needed, the per-file numbers already live in results/model_comparison_AB_scc.csv.

Two families of tests, each Holm-corrected within itself:

  FAMILY 1  "does it beat chance?"
      For every (experiment, model): Wilcoxon signed-rank, one-sided greater,
      on the 12 paired differences  macro_f1[file] - chance[file].
      chance[file] = stratified-random macro-F1 for that file, i.e. predictions
      drawn from the file's own empirical class prior. Measured by simulation
      (N_SIM draws) rather than assumed, because macro-F1 of a random predictor
      under class imbalance has no clean closed form.

  FAMILY 2  "does it beat base+eng?"
      For every (experiment, model): Wilcoxon signed-rank, two-sided, on the 12
      paired differences  macro_f1[file] - macro_f1_baseeng_samemodel[file].
      Model is held FIXED across the comparison so the test measures the feature
      set / method, not a lucky model pick.

Effect size is the matched-pairs rank-biserial correlation (r = (W+ - W-)/W_tot),
reported alongside the median paired delta. n=12 pairs, so the smallest
achievable two-sided exact p is 2/2^12 ~= 0.00049.

Output: results/paired_tests_AB_scc.csv  +  a printed summary.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
RAW_CSV = os.path.join(ROOT, "results", "model_comparison_AB_scc.csv")
OUT_CSV = os.path.join(ROOT, "results", "paired_tests_AB_scc.csv")

N_SIM = 4000
REFERENCE = "base+eng"
ALPHA = 0.05


def _strat_chance(y, rng):
    scores = [
        f1_score(y, rng.choice(y, len(y)), average="macro", zero_division=0)
        for _ in range(N_SIM)
    ]
    return float(np.mean(scores))


def chance_per_file():
    """Stratified-random macro-F1 per evaluation unit, A-vs-B framing.

    12 per-genre units, plus 4 "pooled" units (all three genres concatenated)
    for the pooled+domain experiment, which trains one model per
    (method, threshold) over all genres and so has only 4 units, not 12.
    """
    rng = np.random.default_rng(0)
    out = {}
    for method in ("ICI", "MIR"):
        for thresh in ("0.05", "0.1"):
            pooled = []
            for genre in ("art", "fashion", "scenery"):
                path = os.path.join(
                    LABEL_DIR, genre, f"label_{genre}_SCC_{method}_t{thresh}.csv"
                )
                lab = pd.read_csv(path)["label"]
                y = lab[lab != "C"].to_numpy()
                out[(genre, method, float(thresh))] = _strat_chance(y, rng)
                pooled.append(y)
            out[("pooled", method, float(thresh))] = _strat_chance(
                np.concatenate(pooled), rng
            )
    return out


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, order preserved."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def rank_biserial(diffs):
    """Matched-pairs rank-biserial: (W+ - W-) / (W+ + W-), zeros dropped."""
    d = diffs[diffs != 0]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    w_pos = ranks[d > 0].sum()
    w_neg = ranks[d < 0].sum()
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total else 0.0


def signed_rank(diffs, alternative):
    """Wilcoxon with the degenerate cases handled explicitly."""
    d = np.asarray(diffs, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    try:
        return float(wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def main():
    raw = pd.read_csv(RAW_CSV)
    chance = chance_per_file()
    raw["chance"] = [
        chance[(g, m, float(t))]
        for g, m, t in zip(raw["genre"], raw["method"], raw["threshold"])
    ]

    key = ["genre", "method", "threshold"]
    ref = raw[raw["experiment"] == REFERENCE][key + ["model", "macro_f1_mean"]]
    ref = ref.rename(columns={"macro_f1_mean": "ref_f1"})

    rows = []
    for (exp, model), g in raw.groupby(["experiment", "model"]):
        g = g.sort_values(key)
        if len(g) not in (12, 4):
            print(f"skip {exp} / {model}: {len(g)} units, expected 12 or 4")
            continue

        d_chance = (g["macro_f1_mean"] - g["chance"]).to_numpy()

        merged = g.merge(ref, on=key + ["model"], how="left")
        has_ref = merged["ref_f1"].notna().all() and exp != REFERENCE
        d_ref = (merged["macro_f1_mean"] - merged["ref_f1"]).to_numpy() if has_ref else None

        rows.append({
            "experiment": exp,
            "model": model,
            "n_units": len(g),
            "macro_f1_mean": g["macro_f1_mean"].mean(),
            "chance_mean": g["chance"].mean(),
            "delta_chance_mean": d_chance.mean(),
            "delta_chance_median": float(np.median(d_chance)),
            "wins_vs_chance": int((d_chance > 0).sum()),
            "min_p_reachable": 1.0 / (2 ** len(g)),
            "p_chance": signed_rank(d_chance, "greater"),
            "rb_chance": rank_biserial(d_chance),
            "delta_ref_mean": d_ref.mean() if d_ref is not None else np.nan,
            "delta_ref_median": float(np.median(d_ref)) if d_ref is not None else np.nan,
            "wins_vs_ref": int((d_ref > 0).sum()) if d_ref is not None else np.nan,
            "p_ref": signed_rank(d_ref, "two-sided") if d_ref is not None else np.nan,
            "rb_ref": rank_biserial(d_ref) if d_ref is not None else np.nan,
        })

    res = pd.DataFrame(rows)

    res["p_chance_holm"] = holm(res["p_chance"].to_numpy())
    mask = res["p_ref"].notna()
    res.loc[mask, "p_ref_holm"] = holm(res.loc[mask, "p_ref"].to_numpy())

    res["sig_vs_chance"] = res["p_chance_holm"] < ALPHA
    res["sig_vs_ref"] = res["p_ref_holm"] < ALPHA

    res = res.sort_values("macro_f1_mean", ascending=False)
    res.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV} ({len(res)} tests)\n")

    def fmt(df, cols, headers):
        show = df[cols].copy()
        for c in cols:
            if show[c].dtype.kind == "f":
                show[c] = show[c].round(4)
        show.columns = headers
        return show.to_string(index=False)

    print("=== FAMILY 1: beats stratified-random chance? (one-sided, Holm) ===")
    print(fmt(res,
              ["experiment", "model", "n_units", "macro_f1_mean", "delta_chance_mean",
               "wins_vs_chance", "p_chance", "p_chance_holm", "rb_chance", "sig_vs_chance"],
              ["experiment", "model", "n", "F1", "Δchance", "wins", "p", "p_holm", "r", "sig"]))

    underpowered = res[res["min_p_reachable"] > ALPHA]
    if len(underpowered):
        print("\n  NOTE — cannot reach p<0.05 at any effect size (too few units):")
        for _, r in underpowered.iterrows():
            print(f"    {r['experiment']} / {r['model']}: n={int(r['n_units'])}, "
                  f"smallest reachable one-sided p = {r['min_p_reachable']:.4f}")

    print(f"\n=== FAMILY 2: differs from {REFERENCE} at the same model? (two-sided, Holm) ===")
    sub = res[res["p_ref"].notna()]
    print(fmt(sub,
              ["experiment", "model", "macro_f1_mean", "delta_ref_mean",
               "wins_vs_ref", "p_ref", "p_ref_holm", "rb_ref", "sig_vs_ref"],
              ["experiment", "model", "F1", "Δref", "wins/12", "p", "p_holm", "r", "sig"]))

    print("\n=== summary ===")
    print(f"beat chance after Holm : {int(res['sig_vs_chance'].sum())} / {len(res)}")
    print(f"differ from {REFERENCE}   : {int(res['sig_vs_ref'].sum())} / {int(mask.sum())}")


if __name__ == "__main__":
    main()

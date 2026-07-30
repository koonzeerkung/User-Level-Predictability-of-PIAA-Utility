"""Regenerate results/results_table_scc.png.

Sourced from the existing table's already-computed numbers (most rows come
from one-off scripts that were run and discarded in an earlier session; their
outputs are preserved here as constants rather than re-derived, since the
generating code no longer exists). This run:
  - drops the "regression PG" row (regression-then-threshold method, per
    user request to cut the regression method from the table)
  - adds a new row for the outlier-feature experiment (base+eng+outlier,
    22 features = original 17 base+eng cols + 5 outlier-detector cols from
    add_outlier_features.py), computed fresh from
    results/model_comparison_base_eng.csv (RandomForest/CatBoost/XGBoost only
    -- train_base_eng.py doesn't run LightGBM/LogReg/SVM, so those cells are
    left blank for this row, same convention as the existing "TabPFN vs RF" row).
  - adds two columns: "Chance" (stratified-random macro-F1 baseline for that
    row's task framing) and "Delta" (best model in the row minus chance).

Why chance and not majority-class: macro-F1 scores a constant/majority
predictor near-zero on every non-majority class, so "vs majority" flatters
every result. The stratified-random predictor (sample predictions from the
empirical class prior) is the honest floor for macro-F1. Values below were
measured over the 12 SCC label files, 2000 draws each:

    framing            majority   uniform-random   stratified-random
    3-class A/B/C        0.203         0.322              0.332
    A vs (B+C)           0.428         0.458              0.499
    A vs B (C dropped)   0.386         0.483              0.498

NOTE this table mixes two framings by row -- the "3-class" and
"base+eng+outlier" rows are 3-class (train_models.py / train_base_eng.py),
every other row is A-vs-(B+C). The Chance column now makes that explicit,
and it means the outlier row's raw numbers are NOT directly comparable to
the "base+eng" row above it.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "model_comparison_base_eng.csv")
OUT_PNG = os.path.join(ROOT, "results", "results_table_scc.png")

MODEL_COLS = ["RandomForest", "CatBoost", "LightGBM", "XGBoost", "LogReg / Lin", "SVM / SVR"]

# stratified-random macro-F1 floor per task framing, measured over the 12 SCC
# label files (see module docstring)
CHANCE = {"3class": 0.332, "AvsBC": 0.499}

# rows whose framing is 3-class rather than the table's default A-vs-(B+C)
THREE_CLASS_ROWS = {"3-class", "base+eng+outlier"}

# (experiment, features_label, {model: (mean, std) or None})
ROWS = [
    ("3-class", "base (6)", {
        "RandomForest": (0.373, 0.07), "CatBoost": (0.389, 0.06), "LightGBM": (0.365, 0.05),
        "XGBoost": (0.371, 0.06), "LogReg / Lin": (0.340, 0.04), "SVM / SVR": (0.335, 0.06),
    }),
    ("binary (base)", "base (6)", {
        "RandomForest": (0.544, 0.07), "CatBoost": (0.539, 0.06), "LightGBM": (0.537, 0.06),
        "XGBoost": (0.522, 0.06), "LogReg / Lin": (0.497, 0.09), "SVM / SVR": (0.498, 0.09),
    }),
    ("base+eng", "base+eng (17)", {
        "RandomForest": (0.544, 0.06), "CatBoost": (0.541, 0.06), "LightGBM": (0.539, 0.05),
        "XGBoost": (0.532, 0.05), "LogReg / Lin": (0.525, 0.09), "SVM / SVR": (0.521, 0.08),
    }),
    ("base+eng+emo", "+emo (30)", {
        "RandomForest": (0.542, 0.05), "CatBoost": (0.525, 0.04), "LightGBM": (0.532, 0.04),
        "XGBoost": (0.544, 0.04), "LogReg / Lin": (0.508, 0.05), "SVM / SVR": (0.518, 0.05),
    }),
    ("base+eng+emo+qip", "+emo+qip (38)", {
        "RandomForest": (0.539, 0.05), "CatBoost": (0.525, 0.05), "LightGBM": (0.535, 0.05),
        "XGBoost": (0.527, 0.04), "LogReg / Lin": (0.509, 0.06), "SVM / SVR": (0.523, 0.05),
    }),
    ("eng+emo", "eng+emo (24)", {
        "RandomForest": (0.538, 0.04), "CatBoost": (0.522, 0.03), "LightGBM": (0.533, 0.04),
        "XGBoost": (0.541, 0.04), "LogReg / Lin": (0.496, 0.05), "SVM / SVR": (0.513, 0.04),
    }),
    ("all60", "all60 (60)", {
        "RandomForest": (0.532, 0.06), "CatBoost": (0.518, 0.06), "LightGBM": (0.519, 0.05),
        "XGBoost": (0.526, 0.04), "LogReg / Lin": (0.500, 0.06), "SVM / SVR": (0.513, 0.06),
    }),
    ("pooled+domain", "+genre (19)", {
        "RandomForest": (0.546, 0.05), "CatBoost": (0.545, 0.06), "LightGBM": (0.529, 0.05),
        "XGBoost": (0.533, 0.06), "LogReg / Lin": (0.469, 0.06), "SVM / SVR": (0.521, 0.07),
    }),
    ("base+eng+onehot", "+onehot (126)", {
        "RandomForest": (0.529, 0.07), "CatBoost": (0.522, 0.07), "LightGBM": (0.527, 0.06),
        "XGBoost": (0.524, 0.06), "LogReg / Lin": (0.482, 0.05), "SVM / SVR": (0.472, 0.05),
    }),
    ("onehot only", "onehot (109)", {
        "RandomForest": (0.470, 0.03), "CatBoost": (0.472, 0.04), "LightGBM": (0.476, 0.03),
        "XGBoost": (0.478, 0.03), "LogReg / Lin": (0.462, 0.03), "SVM / SVR": (0.458, 0.04),
    }),
    ("smote", "base+eng (17)", {
        "RandomForest": (0.537, 0.06), "CatBoost": (0.540, 0.06), "LightGBM": (0.530, 0.05),
        "XGBoost": (0.532, 0.05), "LogReg / Lin": (0.524, 0.08), "SVM / SVR": (0.527, 0.07),
    }),
    ("smote+weight", "base+eng (17)", {
        "RandomForest": (0.537, 0.06), "CatBoost": (0.540, 0.06), "LightGBM": (0.530, 0.05),
        "XGBoost": (0.532, 0.05), "LogReg / Lin": (0.524, 0.08), "SVM / SVR": (0.527, 0.07),
    }),
    ("base4+typ2", "typ2 (17)", {
        "RandomForest": (0.546, 0.06), "CatBoost": (0.539, 0.05), "LightGBM": (0.536, 0.04),
        "XGBoost": (0.527, 0.03), "LogReg / Lin": (0.530, 0.07), "SVM / SVR": (0.532, 0.07),
    }),
]

TABPFN_ROW = ("TabPFN vs RF", "base+eng (17)", "RF 0.544 / TabPFN 0.460")
TABPFN_RF = 0.544
TABPFN_TP = 0.460  # measured mean over the 12 SCC files, results/tabpfn_scc.csv


def load_outlier_row():
    df = pd.read_csv(RESULTS_CSV)
    stats = df.groupby("model")["macro_f1_mean"].agg(["mean", "std"])
    vals = {}
    for model in ["RandomForest", "CatBoost", "XGBoost"]:
        vals[model] = (round(stats.loc[model, "mean"], 3), round(stats.loc[model, "std"], 2))
    n_feat = int(df["n_features"].iloc[0])
    return ("base+eng+outlier", f"+outlier ({n_feat})", vals)


def cell_text(entry):
    if entry is None:
        return "–"
    mean, std = entry
    return f"{mean:.3f} ±{std:.2f}"


def best_model(vals):
    present = {k: v for k, v in vals.items() if v is not None}
    return max(present, key=lambda k: present[k][0])


def chance_for(exp_name):
    return CHANCE["3class"] if exp_name in THREE_CLASS_ROWS else CHANCE["AvsBC"]


def delta_color(delta):
    if delta <= 0:
        return "#b00020"
    if delta < 0.03:
        return "#8a6d00"
    return "#1a7f37"


def main():
    rows = ROWS + [load_outlier_row()]

    n_rows = len(rows) + 1  # + TabPFN special row
    n_cols = 2 + len(MODEL_COLS) + 2  # + Chance + Delta

    fig_h = 1.9 + 0.5 * n_rows
    fig, ax = plt.subplots(figsize=(16.5, fig_h))
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows + 2.3)
    ax.axis("off")

    ax.text(0, n_rows + 1.9, "PIAA classification — SCC results  ·  "
                              "mean macro-F1 ± std over 12 files  ·  "
                              "best model per row highlighted",
            fontsize=13, fontweight="bold", va="top")
    ax.text(0, n_rows + 1.35,
            "Chance = stratified-random macro-F1 floor for that row's framing "
            "(3-class 0.332 · A-vs-(B+C) 0.499); Δ = best model − chance.  "
            "\"3-class\" and \"base+eng+outlier\" rows are 3-class, all others A-vs-(B+C) "
            "— their raw F1 is not cross-comparable, Δ is.",
            fontsize=9, style="italic", color="#555555", va="top")

    header_bg = "#1b1b2f"
    highlight_bg = "#dcdcf5"
    highlight_fg = "#2222aa"
    alt_bg = "#f5f2ea"

    col_widths = [1.4, 1.3] + [1.0] * len(MODEL_COLS) + [0.7, 1.0]
    col_edges = [0]
    for w in col_widths:
        col_edges.append(col_edges[-1] + w)
    scale = n_cols / col_edges[-1]
    col_edges = [c * scale for c in col_edges]

    headers = ["Experiment", "Features"] + MODEL_COLS + ["Chance", "Δ vs chance"]
    top = n_rows + 1.0
    row_h = 1.0

    # header row
    for c, htext in enumerate(headers):
        ax.add_patch(plt.Rectangle((col_edges[c], top - row_h), col_edges[c + 1] - col_edges[c],
                                    row_h, facecolor=header_bg, edgecolor="white"))
        ax.text((col_edges[c] + col_edges[c + 1]) / 2, top - row_h / 2, htext,
                color="white", fontsize=10.5, fontweight="bold", ha="center", va="center")

    y = top - row_h
    for i, (exp, feat, vals) in enumerate(rows):
        y -= row_h
        bg = alt_bg if i % 2 == 1 else "white"
        best = best_model(vals)
        for c in range(n_cols):
            ax.add_patch(plt.Rectangle((col_edges[c], y), col_edges[c + 1] - col_edges[c],
                                        row_h, facecolor=bg, edgecolor="#dddddd"))
        ax.text((col_edges[0] + col_edges[1]) / 2, y + row_h / 2, exp,
                fontsize=10, fontweight="bold", ha="center", va="center")
        ax.text((col_edges[1] + col_edges[2]) / 2, y + row_h / 2, feat,
                fontsize=10, ha="center", va="center")
        for c, model in enumerate(MODEL_COLS, start=2):
            entry = vals.get(model)
            txt = cell_text(entry)
            is_best = model == best
            if is_best:
                ax.add_patch(plt.Rectangle((col_edges[c], y), col_edges[c + 1] - col_edges[c],
                                            row_h, facecolor=highlight_bg, edgecolor="#dddddd"))
            color = highlight_fg if is_best else "black"
            weight = "bold" if is_best else "normal"
            ax.text((col_edges[c] + col_edges[c + 1]) / 2, y + row_h / 2, txt,
                    fontsize=10, ha="center", va="center", color=color, fontweight=weight)

        chance = chance_for(exp)
        delta = vals[best][0] - chance
        cc = 2 + len(MODEL_COLS)
        ax.text((col_edges[cc] + col_edges[cc + 1]) / 2, y + row_h / 2, f"{chance:.3f}",
                fontsize=9.5, ha="center", va="center", color="#666666")
        ax.text((col_edges[cc + 1] + col_edges[cc + 2]) / 2, y + row_h / 2, f"{delta:+.3f}",
                fontsize=10.5, ha="center", va="center",
                color=delta_color(delta), fontweight="bold")

    # TabPFN special row (kept as-is from the original table, not model-comparable)
    y -= row_h
    bg = alt_bg if len(rows) % 2 == 1 else "white"
    for c in range(n_cols):
        ax.add_patch(plt.Rectangle((col_edges[c], y), col_edges[c + 1] - col_edges[c],
                                    row_h, facecolor=bg, edgecolor="#dddddd"))
    ax.text((col_edges[0] + col_edges[1]) / 2, y + row_h / 2, TABPFN_ROW[0],
            fontsize=10, fontweight="bold", ha="center", va="center")
    ax.text((col_edges[1] + col_edges[2]) / 2, y + row_h / 2, TABPFN_ROW[1],
            fontsize=10, ha="center", va="center")
    # span the RF/CatBoost cells -- the string is too wide for one column
    # and would otherwise overlap the Features cell
    ax.text((col_edges[2] + col_edges[4]) / 2, y + row_h / 2, TABPFN_ROW[2],
            fontsize=9.5, ha="center", va="center", color=highlight_fg, fontweight="bold")
    for c in range(4, 2 + len(MODEL_COLS)):
        ax.text((col_edges[c] + col_edges[c + 1]) / 2, y + row_h / 2, "–",
                fontsize=10, ha="center", va="center")

    # TabPFN row is A-vs-(B+C); chance/delta keyed off its RF number so the
    # column stays populated, but TabPFN itself (0.460) is BELOW chance.
    cc = 2 + len(MODEL_COLS)
    tab_chance = CHANCE["AvsBC"]
    ax.text((col_edges[cc] + col_edges[cc + 1]) / 2, y + row_h / 2, f"{tab_chance:.3f}",
            fontsize=9.5, ha="center", va="center", color="#666666")
    ax.text((col_edges[cc + 1] + col_edges[cc + 2]) / 2, y + row_h / 2,
            f"RF {TABPFN_RF - tab_chance:+.3f}\nTabPFN {TABPFN_TP - tab_chance:+.3f}",
            fontsize=8.5, ha="center", va="center", fontweight="bold",
            color=delta_color(TABPFN_TP - tab_chance),
            linespacing=1.4)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()

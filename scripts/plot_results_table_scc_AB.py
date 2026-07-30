"""Render results/results_table_scc_AB.png from
results/model_comparison_AB_scc_agg.csv (produced by
scripts/train_all_AB_scc.py).

Visual style is adapted directly from scripts/plot_results_table_scc.py
(dark navy header row, alternating row shading, best-model-per-row cell
highlighted in light lavender / bold navy, "-" for models an experiment's
source script never runs). Row order matches the existing 3-class table
minus the regression PG row (not present, per prior session) and minus
the original "3-class" row -- once both that row and "binary (base)" are
filtered to A-vs-B they run the same base(6) features with equivalent
balanced class-weighting math and produce near-duplicate numbers, so only
one is kept here, displayed as "base (6)".

This table's numbers are NOT comparable to results_table_scc.png's numbers
1:1 -- every cell here is strict A-vs-B (label=='C' rows dropped), while
the 3-class table's rows are 3-class or A-vs-(B+C). The row displayed as
"base (6)" keys off "binary (base, A-vs-B)" in the CSV because its source
script (train_models_binary.py) originally framed that comparison as
A-vs-(B+C); see the footnote baked into the figure and
scripts/train_all_AB_scc.py's docstring.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGG_CSV = os.path.join(ROOT, "results", "model_comparison_AB_scc_agg.csv")
OUT_PNG = os.path.join(ROOT, "results", "results_table_scc_AB.png")

MODEL_COLS = ["RandomForest", "CatBoost", "LightGBM", "XGBoost", "LogReg / Lin", "SVM / SVR"]

# Stratified-random macro-F1 floor for A-vs-B, measured over the 12 SCC label
# files (2000 draws each). Every row in THIS table shares one framing, so a
# single constant applies throughout -- unlike results_table_scc.png.
# Reference floors for A-vs-B: majority 0.386, uniform-random 0.483,
# stratified-random 0.498. Majority is not used: macro-F1 scores a constant
# predictor 0 on the minority class, which flatters every result.
CHANCE_AB = 0.498
# map the raw sklearn/model dict keys used across the various train_*.py
# scripts onto the display column names above
MODEL_NAME_MAP = {
    "RandomForest": "RandomForest",
    "CatBoost": "CatBoost",
    "LightGBM": "LightGBM",
    "XGBoost": "XGBoost",
    "LogisticRegression": "LogReg / Lin",
    "SVM_RBF": "SVM / SVR",
}

# (experiment key in CSV, display name, features label)
ROW_SPEC = [
    ("binary (base, A-vs-B)", "base (6)", "base (6)"),
    ("base+eng", "base+eng", "base+eng (17)"),
    ("base+eng+emo", "base+eng+emo", "+emo (30)"),
    ("base+eng+emo+qip", "base+eng+emo+qip", "+emo+qip (38)"),
    ("eng+emo", "eng+emo", "eng+emo (24)"),
    ("all60", "all60", "all60 (60)"),
    ("pooled+domain", "pooled+domain", "+genre (19)"),
    ("base+eng+onehot", "base+eng+onehot", "+onehot (126)"),
    ("onehot only", "onehot only", "onehot (109)"),
    ("smote", "smote", "base+eng (17)"),
    ("smote+weight", "smote+weight", "base+eng (17)"),
    ("base4+typ2", "base4+typ2", "typ2 (17)"),
    ("base+eng+outlier", "base+eng+outlier", "+outlier (22)"),
]


def cell_text(entry):
    if entry is None:
        return "–"
    mean, std = entry
    return f"{mean:.3f} ±{std:.2f}"


def best_model(vals):
    present = {k: v for k, v in vals.items() if v is not None}
    if not present:
        return None
    return max(present, key=lambda k: present[k][0])


def delta_color(delta):
    if delta <= 0:
        return "#b00020"
    if delta < 0.03:
        return "#8a6d00"
    return "#1a7f37"


def load_rows():
    df = pd.read_csv(AGG_CSV)
    rows = []
    for exp_key, exp_label, feat_label in ROW_SPEC:
        sub = df[df["experiment"] == exp_key]
        vals = {}
        for raw_name, disp_name in MODEL_NAME_MAP.items():
            hit = sub[sub["model"] == raw_name]
            if len(hit) == 1:
                vals[disp_name] = (round(float(hit["macro_f1_mean"].iloc[0]), 3),
                                    round(float(hit["macro_f1_std"].iloc[0]), 2))
            else:
                vals[disp_name] = None
        rows.append((exp_label, feat_label, vals))
    return rows


def load_tabpfn_row():
    df = pd.read_csv(AGG_CSV)
    sub = df[df["experiment"] == "TabPFN vs RF"]
    if sub.empty:
        return None
    rf = sub[sub["model"] == "RandomForest"]
    tp = sub[sub["model"] == "TabPFN"]
    if rf.empty or tp.empty:
        return None
    rf_m = float(rf["macro_f1_mean"].iloc[0])
    tp_m = float(tp["macro_f1_mean"].iloc[0])
    n_feat = int(sub["n_features"].iloc[0])
    return ("TabPFN vs RF", f"base+eng ({n_feat})", f"RF {rf_m:.3f} / TabPFN {tp_m:.3f}",
            rf_m, tp_m)


def main():
    rows = load_rows()
    tabpfn_row = load_tabpfn_row()

    n_rows = len(rows) + (1 if tabpfn_row else 0)
    n_cols = 2 + len(MODEL_COLS) + 1  # + Delta

    fig_h = 1.9 + 0.5 * n_rows
    fig, ax = plt.subplots(figsize=(15.5, fig_h))
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows + 3.0)
    ax.axis("off")

    ax.text(0, n_rows + 2.7,
             "PIAA classification — SCC results, A vs B only (C dropped)  ·  "
             "mean macro-F1 ± std over 12 files  ·  best model per row highlighted",
             fontsize=13, fontweight="bold", va="top")
    ax.text(0, n_rows + 2.1,
             "label=='C' rows dropped entirely (not merged into A or B); \"base (6)\" row differs "
             "from train_models_binary.py's original A-vs-(B+C) framing; duplicate \"3-class\" row "
             "dropped (identical features + weighting once both reduce to A-vs-B).",
             fontsize=9, style="italic", color="#555555", va="top")
    ax.text(0, n_rows + 1.6,
             f"Δ = best model in row − stratified-random chance ({CHANCE_AB:.3f}), the honest "
             "macro-F1 floor for A-vs-B (majority-class scores only 0.386 here because macro-F1 "
             "zeroes the minority class — it flatters every result).",
             fontsize=9, style="italic", color="#555555", va="top")

    header_bg = "#1b1b2f"
    highlight_bg = "#dcdcf5"
    highlight_fg = "#2222aa"
    alt_bg = "#f5f2ea"

    col_widths = [1.4, 1.3] + [1.0] * len(MODEL_COLS) + [0.85]
    col_edges = [0]
    for w in col_widths:
        col_edges.append(col_edges[-1] + w)
    scale = n_cols / col_edges[-1]
    col_edges = [c * scale for c in col_edges]

    headers = ["Experiment", "Features"] + MODEL_COLS + ["Δ vs chance"]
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

        cc = 2 + len(MODEL_COLS)
        if best is None:
            ax.text((col_edges[cc] + col_edges[cc + 1]) / 2, y + row_h / 2, "–",
                    fontsize=10, ha="center", va="center")
        else:
            delta = vals[best][0] - CHANCE_AB
            ax.text((col_edges[cc] + col_edges[cc + 1]) / 2, y + row_h / 2, f"{delta:+.3f}",
                    fontsize=10.5, ha="center", va="center",
                    color=delta_color(delta), fontweight="bold")

    if tabpfn_row:
        y -= row_h
        bg = alt_bg if len(rows) % 2 == 1 else "white"
        for c in range(n_cols):
            ax.add_patch(plt.Rectangle((col_edges[c], y), col_edges[c + 1] - col_edges[c],
                                        row_h, facecolor=bg, edgecolor="#dddddd"))
        ax.text((col_edges[0] + col_edges[1]) / 2, y + row_h / 2, tabpfn_row[0],
                fontsize=10, fontweight="bold", ha="center", va="center")
        ax.text((col_edges[1] + col_edges[2]) / 2, y + row_h / 2, tabpfn_row[1],
                fontsize=10, ha="center", va="center")
        # span the RF/CatBoost cells -- the string is too wide for one column
        # and would otherwise overlap the Features cell
        ax.text((col_edges[2] + col_edges[4]) / 2, y + row_h / 2, tabpfn_row[2],
                fontsize=9.5, ha="center", va="center", color=highlight_fg, fontweight="bold")
        for c in range(4, 2 + len(MODEL_COLS)):
            ax.text((col_edges[c] + col_edges[c + 1]) / 2, y + row_h / 2, "–",
                    fontsize=10, ha="center", va="center")
        cc = 2 + len(MODEL_COLS)
        rf_d, tp_d = tabpfn_row[3] - CHANCE_AB, tabpfn_row[4] - CHANCE_AB
        ax.text((col_edges[cc] + col_edges[cc + 1]) / 2, y + row_h / 2,
                f"RF {rf_d:+.3f}\nTabPFN {tp_d:+.3f}",
                fontsize=8.5, ha="center", va="center", fontweight="bold",
                color=delta_color(tp_d), linespacing=1.4)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()

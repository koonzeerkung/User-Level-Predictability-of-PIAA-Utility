"""
PCA scatter of the full feature set (base+eng+user+emo+qip) currently used
by train_models_full.py, one panel per genre, points = users, colored by the
3-class label. Uses a fixed label combo (CCC/ICI/t0.1) so genres are
comparable; feature matrix itself is label-independent per genre.

Saves results/pca_features.png.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_full import build_full, BASE, ENG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_DIR = os.path.join(ROOT, "label")
OUT = os.path.join(ROOT, "results", "pca_features.png")

COMBO = ("CCC", "ICI", "0.1")          # metric, method, threshold for coloring
GENRES = ["art", "fashion", "scenery"]
COLORS = {"A": "#2ca02c", "B": "#d62728", "C": "#7f7f7f"}  # green/red/grey


def main():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, genre in zip(axes, GENRES):
        feat_df, groups = build_full(genre)
        allcols = [c for k in ("base", "eng", "user", "emo", "qip") for c in groups[k]]

        me, mo, th = COMBO
        lab = pd.read_csv(os.path.join(LABEL_DIR, genre,
                                       f"label_{genre}_{me}_{mo}_t{th}.csv"))
        mg = lab.merge(feat_df, left_on="uid", right_on="user_id", how="inner")

        X = StandardScaler().fit_transform(mg[allcols].to_numpy(dtype=float))
        pca = PCA(n_components=2, random_state=42)
        pcs = pca.fit_transform(X)
        ev = pca.explained_variance_ratio_ * 100
        y = mg["label"].to_numpy()

        for cls in ["C", "B", "A"]:
            mask = y == cls
            ax.scatter(pcs[mask, 0], pcs[mask, 1], s=42, alpha=0.75,
                       c=COLORS[cls], edgecolors="white", linewidths=0.5,
                       label=f"{cls} (n={mask.sum()})")
        ax.set_title(f"{genre}  ({len(allcols)} feat, {me}/{mo}/t{th})", fontsize=11)
        ax.set_xlabel(f"PC1 ({ev[0]:.0f}%)")
        ax.set_ylabel(f"PC2 ({ev[1]:.0f}%)")
        ax.legend(fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.2)

    fig.suptitle("PCA of full feature set (per genre), colored by A/B/C label",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()

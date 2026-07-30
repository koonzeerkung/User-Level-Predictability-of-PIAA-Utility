"""
PCA + KMeans clustering diagnostic for the three candidate feature sets
(base, base+eng, pooled+domain), tested against two label framings:

  k=2 : gain vs loss  -> sign(PG): loss = B (PG<0), gain = A or C (PG>=0)
  k=3 : A vs B vs C   -> the literal 3-class label

Question this answers: does unsupervised structure (KMeans on standardized
features, no label seen) recover the label grouping? Reported via Adjusted
Rand Index (ARI) against the true label, plotted on a PCA(2) projection.

Label config fixed to SCC/ICI/t0.1 (SCC-focus, matches project convention).
Rows pooled across all 3 genres (387 users) for every feature set, so the
"pooled+domain" set is the only one carrying genre_art/genre_fashion as
actual model inputs -- base and base+eng are evaluated on the same 387 rows
without seeing genre.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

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


GIAA_COLS = ["giaa_srocc", "giaa_ccc"]


def load_pooled():
    """Join base+eng+giaa features + label across all 3 genres -> 387 rows."""
    frames = []
    for g in GENRES:
        beh = pd.read_csv(os.path.join(ROOT, "feature", g, f"{g}_behavioral.csv"))
        ceng = pd.read_csv(os.path.join(ROOT, f"{g}_c_features.csv.bak"))
        tier1 = pd.read_csv(os.path.join(ROOT, "feature", g, "tier1_features.csv"))
        lbl = pd.read_csv(
            os.path.join(ROOT, "label", g, f"label_{g}_{METRIC}_{METHOD}_t{THRESH}.csv")
        )
        m = beh.merge(ceng, on="user_id", suffixes=("", "_eng"))
        m = m.merge(tier1[["user_id"] + GIAA_COLS], on="user_id", how="left")
        m = m.merge(lbl, left_on="user_id", right_on="uid", how="inner")
        m["genre_art"] = int(g == "art")
        m["genre_fashion"] = int(g == "fashion")
        m["genre_name"] = g
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def build_sets(df):
    return {
        "base": BASE_COLS,
        "base+giaa": BASE_COLS + GIAA_COLS,
        "base+eng+giaa": BASE_COLS + ENG_COLS + GIAA_COLS,
    }


def gain_loss(label):
    return np.where(label == "B", "loss", "gain")


def main():
    df = load_pooled()
    feature_sets = build_sets(df)
    y3 = df["label"].to_numpy()
    y2 = gain_loss(y3)

    fig, axes = plt.subplots(3, 2, figsize=(11, 14))
    fig.suptitle(
        f"PCA + KMeans vs true label  (SCC/{METHOD}/t{THRESH}, pooled 387 users)",
        fontsize=13, fontweight="bold",
    )

    color_maps = {
        2: {"gain": "#2a78d6", "loss": "#e34948"},
        3: {"A": "#2a78d6", "C": "#eda100", "B": "#e34948"},
    }
    marker_maps = {
        2: {"gain": "o", "loss": "^"},
        3: {"A": "o", "C": "s", "B": "^"},
    }

    summary = []
    for row, (set_name, cols) in enumerate(feature_sets.items()):
        X = StandardScaler().fit_transform(df[cols].to_numpy(dtype=float))
        pcs = PCA(n_components=2, random_state=42).fit_transform(X)
        ev = PCA(n_components=2, random_state=42).fit(X).explained_variance_ratio_ * 100

        for col, (k, y_true, cmap, mmap) in enumerate(
            [(2, y2, color_maps[2], marker_maps[2]), (3, y3, color_maps[3], marker_maps[3])]
        ):
            ax = axes[row, col]
            km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
            ari = adjusted_rand_score(y_true, km.labels_)
            summary.append({"feature_set": set_name, "k": k, "n_features": len(cols), "ARI": ari})

            # background: KMeans cluster assignment as filled color regions via voronoi-ish scatter shading
            for cl in range(k):
                mask = km.labels_ == cl
                ax.scatter(
                    pcs[mask, 0], pcs[mask, 1],
                    s=90, facecolor="none", edgecolor=f"C{cl}", linewidth=1.6,
                    label=f"cluster {cl}", zorder=2,
                )
            # foreground: true label as color+marker (fill)
            for lab in cmap:
                mask = y_true == lab
                ax.scatter(
                    pcs[mask, 0], pcs[mask, 1],
                    s=28, c=cmap[lab], marker=mmap[lab], label=f"true {lab}", zorder=3,
                )

            ax.set_title(f"{set_name} · k={k} · ARI={ari:.3f}", fontsize=10)
            ax.set_xlabel(f"PC1 ({ev[0]:.0f}%)", fontsize=8)
            ax.set_ylabel(f"PC2 ({ev[1]:.0f}%)", fontsize=8)
            ax.tick_params(labelsize=7)
            if row == 0 and col == 1:
                ax.legend(fontsize=6, loc="upper right", framealpha=0.85, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = os.path.join(ROOT, "results", "pca_kmeans_diagnostic_giaa.png")
    plt.savefig(out_path, dpi=150)
    print(f"saved {out_path}")

    summary_df = pd.DataFrame(summary)
    summary_csv = os.path.join(ROOT, "results", "pca_kmeans_ari_giaa.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

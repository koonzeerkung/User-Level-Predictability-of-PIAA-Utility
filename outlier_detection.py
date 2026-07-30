#!/usr/bin/env python3
"""Flag outlier raters in {genre}_c_features.csv and cross-tab against a label file.

Three unsupervised detectors, all fit on standardized feature columns:
  - IsolationForest: tree-based, handles non-Gaussian / nonlinear structure.
  - EllipticEnvelope (robust Mahalanobis distance): assumes elliptical
    (roughly Gaussian) structure, sensitive to genuinely multivariate outliers
    that per-feature thresholds (like ITU-style rater screening) would miss.
  - LocalOutlierFactor: density-based, flags LOCAL outliers (points sparse
    relative to their own neighborhood) that the two global methods above
    can miss -- e.g. a user embedded in a small, unusual sub-cluster of
    similarly-behaving raters wouldn't stand out globally.

Usage:
    python3 outlier_detection.py --genre art --label label_art_SCC_MIR_t0.1.csv
"""

import argparse
import os

import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# columns that are themselves outlier-detector output, added to
# {genre}_c_features.csv by add_outlier_features.py in an earlier run --
# must never be fed back in as input features.
NON_FEATURE_COLS = {
    "user_id", "is_outlier_iso", "iso_score", "is_outlier_maha", "maha_score",
    "is_outlier_both", "is_outlier_lof", "lof_score", "is_outlier_all3",
}


def load_data(genre: str, label_name: str):
    feat_path = os.path.join(BASE_DIR, f"{genre}_c_features.csv")
    label_path = os.path.join(BASE_DIR, "label", genre, label_name)

    feat_df = pd.read_csv(feat_path)
    stale_cols = [c for c in feat_df.columns if c in NON_FEATURE_COLS and c != "user_id"]
    feat_df = feat_df.drop(columns=stale_cols)
    label_df = pd.read_csv(label_path)
    merged = feat_df.merge(label_df, left_on="user_id", right_on="uid", how="inner")
    return feat_df, merged


def detect_outliers(feat_df: pd.DataFrame, contamination: float):
    feature_cols = [c for c in feat_df.columns if c not in NON_FEATURE_COLS]
    X = StandardScaler().fit_transform(feat_df[feature_cols])

    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=0)
    iso_pred = iso.fit_predict(X)
    iso_score = iso.decision_function(X)  # lower = more outlying

    ee = EllipticEnvelope(contamination=contamination, random_state=0)
    ee_pred = ee.fit_predict(X)
    ee_score = ee.decision_function(X)  # lower = more outlying (neg. Mahalanobis-based)

    lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination, novelty=False)
    lof_pred = lof.fit_predict(X)
    lof_score = lof.negative_outlier_factor_  # lower = more outlying

    out = feat_df[["user_id"]].copy()
    out["iso_outlier"] = iso_pred == -1
    out["iso_score"] = iso_score
    out["maha_outlier"] = ee_pred == -1
    out["maha_score"] = ee_score
    out["lof_outlier"] = lof_pred == -1
    out["lof_score"] = lof_score
    out["both_flagged"] = out["iso_outlier"] & out["maha_outlier"]
    out["all3_flagged"] = out["iso_outlier"] & out["maha_outlier"] & out["lof_outlier"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genre", default="art", choices=["art", "fashion", "scenery"])
    ap.add_argument("--label", default="label_art_SCC_MIR_t0.1.csv")
    ap.add_argument("--contamination", type=float, default=0.1)
    args = ap.parse_args()

    label_name = args.label if args.genre in args.label else args.label.replace(
        "label_art_", f"label_{args.genre}_"
    )

    feat_df, merged = load_data(args.genre, label_name)
    flags = detect_outliers(feat_df, args.contamination)

    merged = merged.merge(flags, on="user_id", how="left")

    print(f"\n=== genre={args.genre} label={label_name} n_users={len(merged)} ===\n")

    print("-- outlier flag counts --")
    print(f"IsolationForest flagged : {flags['iso_outlier'].sum()}")
    print(f"Mahalanobis flagged     : {flags['maha_outlier'].sum()}")
    print(f"LOF flagged             : {flags['lof_outlier'].sum()}")
    print(f"Iso & Maha agree        : {flags['both_flagged'].sum()}")
    print(f"All 3 agree             : {flags['all3_flagged'].sum()}")

    print("\n-- LOF overlap with iso/maha (how novel is LOF's flag set?) --")
    lof_only = flags[flags["lof_outlier"] & ~flags["iso_outlier"] & ~flags["maha_outlier"]]
    print(f"LOF-flagged but neither iso nor maha flagged it: {len(lof_only)} / {flags['lof_outlier'].sum()}")

    print("\n-- outlier rate by label class --")
    rate_table = merged.groupby("label")[["iso_outlier", "maha_outlier", "lof_outlier", "both_flagged", "all3_flagged"]].mean().round(3)
    count_table = merged.groupby("label").size().rename("n")
    print(pd.concat([count_table, rate_table], axis=1).to_string())

    print("\n-- users flagged by all 3 detectors (most outlying first) --")
    all3 = merged[merged["all3_flagged"]].sort_values("maha_score")
    cols = ["user_id", "label", "consistency_mae", "early_divergence_mae", "user_crowd_corr", "maha_score", "iso_score", "lof_score"]
    cols = [c for c in cols if c in all3.columns]
    if all3.empty:
        print("(none)")
    else:
        print(all3[cols].to_string(index=False))

    print("\n-- users flagged by LOF only (novel finds, sorted by lof_score) --")
    if lof_only.empty:
        print("(none)")
    else:
        lof_only_merged = merged[merged["user_id"].isin(lof_only["user_id"])].sort_values("lof_score")
        cols2 = [c for c in cols if c in lof_only_merged.columns]
        print(lof_only_merged[cols2].to_string(index=False))


if __name__ == "__main__":
    main()

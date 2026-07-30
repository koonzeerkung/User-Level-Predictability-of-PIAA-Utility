#!/usr/bin/env python3
"""Append outlier detection columns to each genre's {genre}_c_features.csv.

Adds, per user:
  is_outlier_iso   - 1 if IsolationForest flags this user as an outlier
  iso_score        - IsolationForest decision_function score (lower = more outlying)
  is_outlier_maha  - 1 if robust Mahalanobis distance (EllipticEnvelope) flags this user
  maha_score       - EllipticEnvelope decision_function score (lower = more outlying)
  is_outlier_both  - 1 if both detectors agree

Fit purely on the existing feature columns (no label leakage). Overwrites
{genre}_c_features.csv in place; a one-time .bak copy of the pre-existing file
should already exist alongside it.
"""

import os

import pandas as pd

from outlier_detection import detect_outliers

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GENRES = ["art", "fashion", "scenery"]
CONTAMINATION = 0.1


def add_outlier_columns(genre: str):
    feat_path = os.path.join(BASE_DIR, f"{genre}_c_features.csv")
    feat_df = pd.read_csv(feat_path)

    flags = detect_outliers(feat_df, CONTAMINATION)
    flags = flags.rename(
        columns={
            "iso_outlier": "is_outlier_iso",
            "maha_outlier": "is_outlier_maha",
            "both_flagged": "is_outlier_both",
        }
    )
    flags["is_outlier_iso"] = flags["is_outlier_iso"].astype(int)
    flags["is_outlier_maha"] = flags["is_outlier_maha"].astype(int)
    flags["is_outlier_both"] = flags["is_outlier_both"].astype(int)

    out_df = feat_df.merge(flags, on="user_id", how="left")
    out_df.to_csv(feat_path, index=False)
    return out_df


def main():
    for genre in GENRES:
        out_df = add_outlier_columns(genre)
        n_flagged = out_df["is_outlier_both"].sum()
        print(f"{genre}: wrote {out_df.shape[1]} columns, {n_flagged} both-flagged outliers")


if __name__ == "__main__":
    main()

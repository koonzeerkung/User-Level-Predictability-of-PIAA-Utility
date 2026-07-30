# Classification Features & Labels

Task: classify each user (per domain) into a **personalization-utility class** — does PIAA finetuning help this user versus the GIAA baseline?

- **Unit of analysis:** one row per `(user_id, domain)`. 129 users × 3 domains (art / fashion / scenery) = 387 rows.
- **Source data:** `XPASS-Simple(used)/dataset/maked/ratings.csv`, GIAA/PIAA reports under `XPASS-Simple(used)/reports/`.
- **Score used throughout:** the `Aesthetic` column of `ratings.csv` (integer scale).
- **Deduplication rule:** when a user rated the same picture twice, the **first** occurrence in file order is the rating (except where duplicates are the signal — see `retest_reliability` and `consistency_mae`).

---

## 1. Class labels — `label/`

Measures whether personalization helps, per user.

**Performance Gap (PG):**

```
PG = PIAA_finetune(metric) − GIAA(metric)
```

- `GIAA(metric)` = per-user metric from the NIMA report (`reports/exp/v3_fold*/{domain}/*NIMA*.json`).
- `PIAA_finetune(metric)` = per-user metric from the finetune report (`*_{ICI|MIR}_*_finetune.json`).
- Both stored under `per_user_metrics.{uid}.{domain}.{srocc|ccc}`. Each user appears in exactly one CV test fold; the 5 folds are concatenated.

**Class rule** (threshold `t`):

| Class | Condition | Meaning |
|-------|-----------|---------|
| **A** | `PG > t`        | personalization clearly helps |
| **B** | `PG < 0`        | personalization hurts (backfire) |
| **C** | `0 ≤ PG ≤ t`    | negligible change |

**Variants → 24 files.** metric `M ∈ {SCC, CCC}` × head `H ∈ {ICI, MIR}` × threshold `t ∈ {0.05, 0.1}` × domain `D ∈ {art, fashion, scenery}`.
File: `label/.../label_{domain}_{M}_{H}_t{t}.csv`
Columns: `genre, uid, GIAA_M, PIAA_H_M, PG, t, label`.
Note: `SCC` = the report's `srocc` field. `B` counts are independent of `t`.

---

## 2. Tier-1 features — `feature/{domain}/tier1_features.csv`

The strongest predictors of personalization utility: **headroom** (room to improve) + **learnability** (can a model fit this user). All available *before* finetuning, so no label leakage.

Columns: `user_id, domain, giaa_srocc, giaa_ccc, typicality_rate, retest_reliability, retest_n_pairs`.

### `giaa_srocc`, `giaa_ccc` — baseline fit
Per-user GIAA (NIMA) metrics, read from `per_user_metrics.{uid}.{domain}` in the NIMA reports.
Low baseline ⇒ large headroom ⇒ likelier class A. Legitimate feature because GIAA runs before the finetune decision.

### `typicality_rate` — agreement with the crowd
Fraction of a user's pictures whose score falls inside the crowd consensus band.

For each picture: over all users who rated it, compute `mean` and sample `sd` (ddof=1) of `Aesthetic` (see `{domain}_picture_stats.csv`). A user's rating on that picture is **typical (label 1)** iff

```
mean − sd ≤ score ≤ mean + sd
```

`typicality_rate` = mean of these per-picture labels over all pictures the user rated (from `{domain}_user_typicality.csv`).
Low typicality ⇒ user diverges from the population model ⇒ personalization pays ⇒ likelier class A.

### `retest_reliability` — self-consistency (test–retest)
Pearson correlation between a user's **first** and **second** ratings across the pictures they rated twice:

```
retest_reliability = pearson( first_scores, second_scores )   over duplicate-rated items
retest_n_pairs     = number of such duplicate items (≈ 11–12 per user)
```

Reliable raters have a higher achievable ceiling (a user's own SCC cannot exceed their self-agreement) and stable preferences a model can learn.
Empirically: corr(reliability, PG_CCC) = **0.337** (stronger than GIAA), class A mean 0.634 > B/C 0.58. Strong for CCC-labeled tasks, weak for SCC (there `giaa_srocc` headroom dominates).
Distinct from the error-form `consistency_mae` below (redundancy only −0.52; the error-form is near-useless for the task).

---

## 3. Behavioral features — `feature/{domain}/{domain}_behavioral.csv`

Replicates `XPASS-Simple(used)/scripts/build_feature_table.py`. Columns: `user_id, domain, consistency_mae, consistency_n_pairs, early_divergence_mae, early_n_items`.

### `consistency_mae` — intra-rater test–retest error
Mean absolute difference between the two ratings a user gave to the same picture, averaged over their duplicate-rated pictures:

```
consistency_mae     = mean( |first_score − second_score| )   over duplicate items
consistency_n_pairs = count of those duplicate items
```

Note: this is the *error* (L1) form of self-consistency; `retest_reliability` is the *correlation* form and predicts the task far better.

### `early_divergence_mae` — divergence from consensus (early session)
How far a user's early ratings depart from the crowd, using a leave-one-out (LOO) population mean so the user never compares against themselves.

For each `(domain, sample)`:
```
pop_mean_loo = (sum_of_all_scores − user_score) / (count − 1)
```
Then per user, sort their ratings by `sample_id`, take the first `n_early = max(10, floor(0.3 × N))` items (drop items where `count ≤ 1`):
```
early_divergence_mae = mean( |score − pop_mean_loo| )   over early items
early_n_items        = count used
```

High divergence ⇒ population model mismatches the user ⇒ personalization helps. corr with PG_CCC = 0.369 (top behavioral predictor).

---

## 4. Picture statistics — `feature/{domain}/{domain}_picture_stats.csv`

Support table for `typicality_rate`. Columns: `sample_id, n_users, mean, sd`.
Per picture: `n_users` = raters (a subset of 129, not all), `mean`/`sd` = mean and sample sd (ddof=1) of `Aesthetic` over those raters. `sd` blank when `n_users < 2`.

---

## File map

```
classification/
├── FEATURES.md                       (this file)
├── label/
│   └── label_{domain}_{M}_{H}_t{t}.csv        (24 files)
└── feature/{domain}/
    ├── tier1_features.csv
    ├── {domain}_behavioral.csv
    ├── {domain}_user_typicality.csv
    └── {domain}_picture_stats.csv
```

## Leakage — do NOT use as features
`piaa_*`, `delta_*` / PG, and the split-half `delta_h1/h2` reliability are all derived from the finetune result — they **are** the label. Use only GIAA-side and rating-behavior features listed above. `fold` is a CV artifact, not a feature.

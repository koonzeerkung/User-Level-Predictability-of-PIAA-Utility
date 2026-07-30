# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this directory is

`classification` is a **data-only stage** of the larger JAIST aesthetics pipeline
(`/home/wowza/JAIST/pipeline/`). It contains **no source code** — only 33 CSV
artifacts produced by upstream stages and consumed by a downstream classifier.
There is nothing to build, lint, or test here.

The purpose: decide, per user, whether **personalized** image-aesthetics
assessment (PIAA) beats a **generic** model (GIAA) — framed as a 3-class
classification problem (`label` in `{A, B, C}`) driven by hand-built user/image
features.

Two independent axes flow through everything: **genre** (`art` / `fashion` /
`scenery`) and, for labels only, the correlation metric + PIAA method + threshold
(see naming convention below).

## Layout

```
feature/{genre}/{genre}_behavioral.csv        # per-user behavioral features (129 users)
feature/{genre}/{genre}_picture_stats.csv     # per-image rating aggregates (~2k images)
feature/{genre}/{genre}_user_typicality.csv   # long-form user×image typicality (~27k–30k rows)
label/{genre}/label_{genre}_{METRIC}_{METHOD}_t{THRESH}.csv   # classification targets (129 users)
```

## Feature schemas (X)

- **`*_behavioral.csv`** — one row per user (`user_id`, `domain`).
  `consistency_mae` / `consistency_n_pairs` = rating self-consistency over repeat
  pairs. `early_divergence_mae` / `early_n_items` = how much a user's early ratings
  diverge from the norm.
- **`*_picture_stats.csv`** — one row per image (`sample_id`): `n_users` raters,
  `mean`, `sd` of ratings. Image difficulty / ambiguity signal.
- **`*_user_typicality.csv`** — long form (`user_id`, `sample_id`): continuous
  `score` plus a binary `label` (0/1) marking whether that user is typical on that
  image. **This `label` column is a feature, unrelated to the target `label`.**

## Label schema (y)

`label/*` files hold the target. Header:
`genre, uid, GIAA_{METRIC}, PIAA_{METHOD}_{METRIC}, PG, t, label`

- `uid` — user index (joins to `user_id` in feature files).
- `GIAA_{METRIC}` — generic-model correlation with the user's ratings.
- `PIAA_{METHOD}_{METRIC}` — personalized-model correlation for the same user.
- **`PG` = personalization gain** = `PIAA − GIAA`. The whole target derives from this.
- `t` — threshold (matches the filename), redundant per row.
- **`label`** — the 3-class target, defined purely by `PG` vs `t`:
  - **A**: `PG > t`  — personalization clearly helps
  - **C**: `0 ≤ PG ≤ t` — negligible gain
  - **B**: `PG < 0`  — personalization hurts

Because the A/C boundary is exactly `t`, class balance shifts with the threshold
(e.g. art SCC/MIR: t0.1 → A26/B45/C58; t0.05 → A46/B45/C38). B is threshold-invariant.

### Filename tokens
`label_{genre}_{METRIC}_{METHOD}_t{THRESH}.csv`
- `METRIC` ∈ `{SCC, CCC}` — correlation used (Spearman vs Concordance).
- `METHOD` ∈ `{ICI, MIR}` — which PIAA model produced the personalized scores.
- `THRESH` ∈ `{0.05, 0.1}` — the `t` cutoff.

Each genre has all 8 combinations (2 metrics × 2 methods × 2 thresholds).

## Working here

Prefer inspecting CSVs with `ctx_execute` (shell/python) over dumping raw files
into context. `.claude/settings.local.json` pre-allows the context-mode tools for
this reason.

Key joins: `label.uid` ↔ `feature.user_id`; `picture_stats.sample_id` ↔
`user_typicality.sample_id`. Behavioral + picture_stats + typicality are the
feature sources; a `label/*` file is the target — pick metric/method/threshold to
match the experiment.

"""
Rerun all 14 "PIAA classification" experiment rows (+ the TabPFN one-off) as
STRICT binary A-vs-B classification on the 12 SCC label files
(label/*/label_*_SCC_*.csv). label=='C' rows are DROPPED entirely (never
merged into A or B). Companion to scripts/plot_results_table_scc_AB.py.

Every experiment reuses the ORIGINAL script's feature-loading function(s)
and model configuration(s) UNCHANGED (imported directly, not re-implemented)
-- see the per-experiment `run_*` function below for which script it comes
from. The only changes vs. the original scripts are:
  - filter merged rows to label in {A, B} before building X/y
  - y = LabelEncoder().fit(["A", "B"]).transform(...)  (A=0, B=1 -- direction
    is arbitrary, f1(average="macro") is symmetric in the two classes)
  - average='macro' kept in f1_score even though there are now only 2
    classes, for consistency with every other row in the project's tables
  - CV fallback: StratifiedKFold normally uses n_splits=5, but if a given
    label file's minority class (A or B) has fewer than 5 members after the
    C-drop, n_splits is reduced to max(2, min_class_count) FOR THAT FILE
    ONLY, and logged. NOTE: verified empirically (see report) that all 12
    SCC files have min(n_A, n_B) >= 11, so this fallback path is never
    actually exercised here -- it exists purely defensively per spec.

Four rows -- base+eng+emo (30), base+eng+emo+qip (38), eng+emo (24), all60
(60) -- were originally produced by a script/config that plot_results_table_
scc.py's own docstring says no longer exists ("most rows come from one-off
scripts ... discarded ... preserved as constants"). train_models_full.py's
current ABLATIONS dict cannot reproduce the first three exactly (it always
folds the 22-col "user" demographic group in before "+emo"/"+qip", which
those three historical rows' feature counts rule out). Rather than guess at
new feature engineering, we reconstruct these four using train_models_full's
OWN unchanged group-builder functions (build_eng/build_emo/build_qip/
build_full), selecting a different subset of groups than ABLATIONS does.
The reconstructed column counts match the historical row labels exactly
(30/38/24/60), which is the basis for trusting this reconstruction. Flagged
again in the final report as a judgment call, not a re-guess of feature
engineering.

Outputs:
  results/model_comparison_AB_scc.csv      long form: one row per
                                            genre/method/threshold/experiment/model
                                            (pooled+domain rows use genre="pooled")
  results/model_comparison_AB_scc_agg.csv  compact: one row per experiment/model,
                                            mean + std of macro_f1_mean across the
                                            12 (or 4, for pooled+domain) files --
                                            same aggregation convention as
                                            plot_results_table_scc.py's
                                            load_outlier_row() (mean/std of the
                                            per-file means, not mean of per-file stds)
"""

import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
LABEL_DIR = os.path.join(ROOT, "label")
RESULTS_DIR = os.path.join(ROOT, "results")
LONG_CSV = os.path.join(RESULTS_DIR, "model_comparison_AB_scc.csv")
AGG_CSV = os.path.join(RESULTS_DIR, "model_comparison_AB_scc_agg.csv")

sys.path.insert(0, SCRIPTS_DIR)

import train_models as tm_base            # noqa: E402  (row 1: 3-class)
import train_models_binary as tm_bin       # noqa: E402  (row 2: binary base)
import train_models_full as tm_full        # noqa: E402  (rows 4-7,9,10,13 feature/model building blocks)
import train_base_eng as tm_baseeng        # noqa: E402  (rows 3,14)
import train_pooled_scc as tm_pooled       # noqa: E402  (row 8)
import train_onehot_scc as tm_onehot       # noqa: E402  (rows 9,10)
import train_smote_scc as tm_smote         # noqa: E402  (rows 11,12)
import train_typ2_scc as tm_typ2           # noqa: E402  (row 13)

TABPFN_OK = True
TABPFN_ERR = None
try:
    import train_tabpfn_scc as tm_tabpfn   # noqa: E402  (TabPFN vs RF row)
except Exception as e:  # pragma: no cover - environment dependent
    TABPFN_OK = False
    TABPFN_ERR = repr(e)

N_REPEATS = 5
OUTLIER_COLS = ["is_outlier_iso", "iso_score", "is_outlier_maha", "maha_score", "is_outlier_both"]
FALLBACK_LOG = []  # (label_tag, min_class_count, n_splits_used)
SKIPPED = []       # (row_name, reason)


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

def scc_label_files():
    return sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*_SCC_*.csv")))


def parse_label_filename(path):
    name = os.path.basename(path).replace("label_", "").replace(".csv", "")
    genre, metric, method, thresh = name.split("_")
    return genre, metric, method, thresh.replace("t", "")


def make_ab(label_df, feat_df, left_on="uid", right_on="user_id"):
    """Merge label+features, DROP label=='C', encode y (A=0, B=1)."""
    merged = label_df.merge(feat_df, left_on=left_on, right_on=right_on, how="inner")
    merged = merged[merged["label"].isin(["A", "B"])].reset_index(drop=True)
    le = LabelEncoder().fit(["A", "B"])
    y = le.transform(merged["label"].to_numpy())
    return merged, y


def n_splits_for(y, label_tag):
    counts = np.bincount(y)
    min_count = int(counts.min())
    if min_count >= 5:
        return 5
    n_splits = max(2, min_count)
    FALLBACK_LOG.append((label_tag, min_count, n_splits))
    return n_splits


def fit_native_balanced(model_name, model, Xtr, ytr):
    """class_weight already baked into the model constructor (tm_base /
    tm_baseeng style) -- only XGBoost needs a manual sample_weight."""
    if model_name == "XGBoost":
        model.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        model.fit(Xtr, ytr)
    return model


def fit_manual_weighted(model_name, model, Xtr, ytr):
    """Per-fold true-ratio class weight injection, exactly as implemented in
    train_models_binary.py / train_models_full.py / train_pooled_scc.py /
    train_onehot_scc.py / train_typ2_scc.py (all use Pipeline step name
    'clf')."""
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    wd = {0: w[0], 1: w[1]}
    if model_name == "CatBoost":
        model.set_params(class_weights=[wd[0], wd[1]])
    elif model_name in ("RandomForest", "LightGBM"):
        model.set_params(class_weight=wd)
    elif model_name in ("LogisticRegression", "SVM_RBF"):
        model.set_params(clf__class_weight=wd)
    if model_name == "XGBoost":
        model.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        model.fit(Xtr, ytr)
    return model


def run_cv(X, y, model_name, tmpl, fit_fn, label_tag):
    n_splits = n_splits_for(y, label_tag)
    scores = []
    for rep in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        for tr, te in skf.split(X, y):
            model = fit_fn(model_name, clone(tmpl), X[tr], y[tr])
            pred = model.predict(X[te])
            scores.append(f1_score(y[te], pred, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def add_rows(sink, experiment, genre, metric, method, thresh, n_features, model_results):
    for model_name, (mean, std) in model_results.items():
        sink.append({
            "experiment": experiment, "genre": genre, "metric": metric,
            "method": method, "threshold": thresh, "n_features": n_features,
            "model": model_name, "macro_f1_mean": mean, "macro_f1_std": std,
        })


# --------------------------------------------------------------------------
# row 1: 3-class -> A-vs-B, base(6) features, tm_base model configs
# --------------------------------------------------------------------------

def run_row1(sink):
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        feat_df = tm_base.load_features(g)
        label_df = pd.read_csv(lp)
        merged, y = make_ab(label_df, feat_df)
        X = merged[tm_base.FEATURE_COLS].to_numpy(dtype=float)
        tag = f"3class_{g}_{mo}_t{th}"
        results = {}
        for model_name, tmpl in tm_base.build_models().items():
            results[model_name] = run_cv(X, y, model_name, tmpl, fit_native_balanced, tag)
        add_rows(sink, "3-class", g, me, mo, th, len(tm_base.FEATURE_COLS), results)
        print(f"[row1 3-class] done {g} {mo} t{th}")


# --------------------------------------------------------------------------
# row 2: binary (base, A-vs-B) -- tm_bin feature loading + manual per-fold
# weighted CV (its existing framing was A-vs-(B+C); we only change the
# label filter / target here, per task instructions)
# --------------------------------------------------------------------------

def run_row2(sink):
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        feat_df = tm_bin.load_features(g)
        label_df = pd.read_csv(lp)
        merged, y = make_ab(label_df, feat_df)
        X = merged[tm_bin.FEATURE_COLS].to_numpy(dtype=float)
        tag = f"binaryAB_{g}_{mo}_t{th}"
        results = {}
        for model_name, tmpl in tm_bin.build_models().items():
            results[model_name] = run_cv(X, y, model_name, tmpl, fit_manual_weighted, tag)
        add_rows(sink, "binary (base, A-vs-B)", g, me, mo, th, len(tm_bin.FEATURE_COLS), results)
        print(f"[row2 binary-AB] done {g} {mo} t{th}")


# --------------------------------------------------------------------------
# row 3: base+eng (17) -- tm_baseeng feature loading MINUS the 5 outlier
# cols (added later for row 14), + its native-weighted 3-model config
# --------------------------------------------------------------------------

def run_row3(sink):
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        feat_df, feat_cols_all = tm_baseeng.load_features(g)
        feat_cols = [c for c in feat_cols_all if c not in OUTLIER_COLS]
        label_df = pd.read_csv(lp)
        merged, y = make_ab(label_df, feat_df)
        X = merged[feat_cols].to_numpy(dtype=float)
        tag = f"baseeng_{g}_{mo}_t{th}"
        results = {}
        for model_name, tmpl in tm_baseeng.build_models().items():
            results[model_name] = run_cv(X, y, model_name, tmpl, fit_native_balanced, tag)
        add_rows(sink, "base+eng", g, me, mo, th, len(feat_cols), results)
        print(f"[row3 base+eng] done {g} {mo} t{th}")


# --------------------------------------------------------------------------
# rows 4-7: reconstructed group combinations from train_models_full's own
# unchanged build_eng / build_emo / build_qip / build_full builders (see
# module docstring for why ABLATIONS itself can't be used unchanged here).
# All use tm_full.build_models() (6 models) + tm_full's own manual per-fold
# weighting logic (fit_manual_weighted, verified identical).
# --------------------------------------------------------------------------

def _merge_fill(base_df, extra_df, extra_cols):
    out = base_df.merge(extra_df, on="user_id", how="left")
    out[extra_cols] = out[extra_cols].fillna(0.0)
    return out


def run_row4to7(sink):
    cache = {}
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        if g not in cache:
            eng_df = tm_full.build_eng(g)                    # user_id + BASE(6) + ENG(11)
            emo_df, emo_cols = tm_full.build_emo(g)           # user_id + 13
            qip_df, qip_cols = tm_full.build_qip(g)           # user_id + 8
            full_df, groups = tm_full.build_full(g)           # user_id + all 60 (cumulative)
            cache[g] = dict(eng_df=eng_df, emo_df=emo_df, emo_cols=emo_cols,
                             qip_df=qip_df, qip_cols=qip_cols, full_df=full_df, groups=groups)
        c = cache[g]
        label_df = pd.read_csv(lp)

        # row 4: base+eng+emo (30)
        df4 = _merge_fill(c["eng_df"], c["emo_df"], c["emo_cols"])
        cols4 = tm_full.BASE + tm_full.ENG + c["emo_cols"]
        merged4, y4 = make_ab(label_df, df4)
        X4 = merged4[cols4].to_numpy(dtype=float)
        tag4 = f"baseengemo_{g}_{mo}_t{th}"
        res4 = {m: run_cv(X4, y4, m, t, fit_manual_weighted, tag4)
                for m, t in tm_full.build_models().items()}
        add_rows(sink, "base+eng+emo", g, me, mo, th, len(cols4), res4)

        # row 5: base+eng+emo+qip (38)
        df5 = _merge_fill(df4, c["qip_df"], c["qip_cols"])
        cols5 = cols4 + c["qip_cols"]
        merged5, y5 = make_ab(label_df, df5)
        X5 = merged5[cols5].to_numpy(dtype=float)
        tag5 = f"baseengemoqip_{g}_{mo}_t{th}"
        res5 = {m: run_cv(X5, y5, m, t, fit_manual_weighted, tag5)
                for m, t in tm_full.build_models().items()}
        add_rows(sink, "base+eng+emo+qip", g, me, mo, th, len(cols5), res5)

        # row 6: eng+emo (24) -- ENG only (no BASE), + emo
        df6 = _merge_fill(c["eng_df"], c["emo_df"], c["emo_cols"])
        cols6 = tm_full.ENG + c["emo_cols"]
        merged6, y6 = make_ab(label_df, df6)
        X6 = merged6[cols6].to_numpy(dtype=float)
        tag6 = f"engemo_{g}_{mo}_t{th}"
        res6 = {m: run_cv(X6, y6, m, t, fit_manual_weighted, tag6)
                for m, t in tm_full.build_models().items()}
        add_rows(sink, "eng+emo", g, me, mo, th, len(cols6), res6)

        # row 7: all60 -- matches tm_full's own "+qip(all)" ABLATION exactly
        cols7 = c["groups"]["base"] + c["groups"]["eng"] + c["groups"]["user"] + \
            c["groups"]["emo"] + c["groups"]["qip"]
        merged7, y7 = make_ab(label_df, c["full_df"])
        X7 = merged7[cols7].to_numpy(dtype=float)
        tag7 = f"all60_{g}_{mo}_t{th}"
        res7 = {m: run_cv(X7, y7, m, t, fit_manual_weighted, tag7)
                for m, t in tm_full.build_models().items()}
        add_rows(sink, "all60", g, me, mo, th, len(cols7), res7)

        print(f"[rows4-7] done {g} {mo} t{th}")


# --------------------------------------------------------------------------
# row 8: pooled+domain -- tm_pooled.build_pooled (3 genres concatenated) +
# genre dummies, tm_pooled.fit_weighted (exact reuse). Only 4
# (method,threshold) combos exist (genres are pooled, not separate) --
# matches how the original pooled+domain row was computed.
# --------------------------------------------------------------------------

def run_row8(sink):
    feat_cache = {}
    for method in tm_pooled.METHODS:
        for thresh in tm_pooled.THRESHOLDS:
            pool = tm_pooled.build_pooled(method, thresh, feat_cache)
            pool = pool[pool["label"].isin(["A", "B"])].reset_index(drop=True)
            le = LabelEncoder().fit(["A", "B"])
            y = le.transform(pool["label"].to_numpy())
            X = pool[tm_pooled.FEATS].to_numpy(dtype=float)
            tag = f"pooled_{method}_t{thresh}"
            results = {}
            for mname, tmpl in tm_pooled.build_models().items():
                n_splits = n_splits_for(y, tag)
                scores = []
                for rep in range(N_REPEATS):
                    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rep)
                    for tr, te in skf.split(X, y):
                        model = tm_pooled.fit_weighted(clone(tmpl), mname, X[tr], y[tr])
                        pred = model.predict(X[te])
                        scores.append(f1_score(y[te], pred, average="macro", zero_division=0))
                results[mname] = (float(np.mean(scores)), float(np.std(scores)))
            add_rows(sink, "pooled+domain", "pooled", "SCC", method, thresh,
                      len(tm_pooled.FEATS), results)
            print(f"[row8 pooled+domain] done SCC {method} t{thresh}")


# --------------------------------------------------------------------------
# rows 9-10: base+eng+onehot / onehot only -- tm_onehot feature loading +
# tm_full.build_models()/run_cv (tm_onehot imports these unchanged)
# --------------------------------------------------------------------------

def run_row9_10(sink):
    cache = {}
    oh_df, OH = tm_onehot.build_onehot_users()
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        if g not in cache:
            eng_df = tm_full.build_eng(g)
            fdf = eng_df.merge(oh_df, on="user_id", how="left")
            fdf[OH] = fdf[OH].fillna(0)
            cache[g] = fdf
        fdf = cache[g]
        label_df = pd.read_csv(lp)
        merged, y = make_ab(label_df, fdf)

        for exp_name, cols in [("base+eng+onehot", tm_full.BASE + tm_full.ENG + OH),
                                ("onehot only", OH)]:
            X = merged[cols].to_numpy(dtype=float)
            tag = f"{exp_name}_{g}_{mo}_t{th}"
            results = {m: run_cv(X, y, m, t, fit_manual_weighted, tag)
                       for m, t in tm_full.build_models().items()}
            add_rows(sink, exp_name, g, me, mo, th, len(cols), results)
        print(f"[rows9-10] done {g} {mo} t{th}")


# --------------------------------------------------------------------------
# rows 11-12: smote / smote+weight -- tm_smote feature loading
# (build_eng -> BASE+ENG, 17), tm_smote.models_plain() + its own
# set_weight/fit_model (exact reuse, incl. train-fold-only SMOTE with
# k_neighbors clamped to nmin-1)
# --------------------------------------------------------------------------

def run_smote_style(strategy, X, y, model_name, tmpl, label_tag):
    from imblearn.over_sampling import SMOTE
    n_splits = n_splits_for(y, label_tag)
    scores = []
    for rep in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        for tr, te in skf.split(X, y):
            Xtr, ytr = X[tr], y[tr]
            if strategy in ("smote", "smote+weight"):
                nmin = int(min(np.bincount(ytr)))
                k = min(5, nmin - 1)
                if k >= 1:
                    Xtr, ytr = SMOTE(k_neighbors=k, random_state=rep).fit_resample(Xtr, ytr)
            weighted = strategy in ("class_weight", "smote+weight")
            model = clone(tmpl)
            tm_smote.fit_model(model, model_name, Xtr, ytr, weighted)
            scores.append(f1_score(y[te], model.predict(X[te]), average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def run_row11_12(sink):
    cache = {}
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        if g not in cache:
            cache[g] = tm_full.build_eng(g)
        fdf = cache[g]
        label_df = pd.read_csv(lp)
        merged, y = make_ab(label_df, fdf)
        X = merged[tm_smote.FEATS].to_numpy(dtype=float)

        for strategy, exp_name in [("smote", "smote"), ("smote+weight", "smote+weight")]:
            tag = f"{exp_name}_{g}_{mo}_t{th}"
            results = {}
            for model_name, tmpl in tm_smote.models_plain().items():
                results[model_name] = run_smote_style(strategy, X, y, model_name, tmpl, tag)
            add_rows(sink, exp_name, g, me, mo, th, len(tm_smote.FEATS), results)
        print(f"[rows11-12 smote] done {g} {mo} t{th}")


# --------------------------------------------------------------------------
# row 13: base4+typ2 (17) -- tm_typ2 feature loading + tm_full's models/CV
# --------------------------------------------------------------------------

def run_row13(sink):
    cache = {}
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        if g not in cache:
            cache[g] = tm_typ2.build_typ2(g)
        fdf = cache[g]
        label_df = pd.read_csv(lp)
        merged, y = make_ab(label_df, fdf)
        X = merged[tm_typ2.SET_B].to_numpy(dtype=float)
        tag = f"typ2_{g}_{mo}_t{th}"
        results = {m: run_cv(X, y, m, t, fit_manual_weighted, tag)
                   for m, t in tm_full.build_models().items()}
        add_rows(sink, "base4+typ2", g, me, mo, th, len(tm_typ2.SET_B), results)
        print(f"[row13 base4+typ2] done {g} {mo} t{th}")


# --------------------------------------------------------------------------
# row 14: base+eng+outlier (22) -- CURRENT tm_baseeng feature loading
# (as-is, outlier cols already added to {genre}_c_features.csv this
# session) + its native-weighted 3-model config
# --------------------------------------------------------------------------

def run_row14(sink):
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        feat_df, feat_cols = tm_baseeng.load_features(g)
        label_df = pd.read_csv(lp)
        merged, y = make_ab(label_df, feat_df)
        X = merged[feat_cols].to_numpy(dtype=float)
        tag = f"baseengoutlier_{g}_{mo}_t{th}"
        results = {}
        for model_name, tmpl in tm_baseeng.build_models().items():
            results[model_name] = run_cv(X, y, model_name, tmpl, fit_native_balanced, tag)
        add_rows(sink, "base+eng+outlier", g, me, mo, th, len(feat_cols), results)
        print(f"[row14 base+eng+outlier] done {g} {mo} t{th}")


# --------------------------------------------------------------------------
# TabPFN vs RF special row -- direct reuse of tm_tabpfn.rf_cv/tabpfn_cv
# logic (duplicated here only to additionally capture std, which the
# originals don't return -- hyperparameters/weighting copied verbatim)
# --------------------------------------------------------------------------

def run_tabpfn_row(sink):
    if not TABPFN_OK:
        SKIPPED.append(("TabPFN vs RF", f"tabpfn import failed: {TABPFN_ERR}"))
        print(f"[tabpfn] SKIPPED: {TABPFN_ERR}")
        return
    from sklearn.ensemble import RandomForestClassifier
    from tabpfn import TabPFNClassifier

    cache = {}
    for lp in scc_label_files():
        g, me, mo, th = parse_label_filename(lp)
        if g not in cache:
            cache[g] = tm_full.build_eng(g)
        fdf = cache[g]
        label_df = pd.read_csv(lp)
        merged, y = make_ab(label_df, fdf)
        X = merged[tm_tabpfn.FEATS].to_numpy(dtype=float)
        tag = f"tabpfn_{g}_{mo}_t{th}"
        n_splits = n_splits_for(y, tag)

        rf_scores, tp_scores = [], []
        for rep in range(N_REPEATS):
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rep)
            for tr, te in skf.split(X, y):
                w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr])
                rf = RandomForestClassifier(n_estimators=300,
                                             class_weight={0: w[0], 1: w[1]},
                                             random_state=42).fit(X[tr], y[tr])
                rf_scores.append(f1_score(y[te], rf.predict(X[te]), average="macro", zero_division=0))

                clf = TabPFNClassifier(device=tm_tabpfn.DEVICE, random_state=42)
                clf.fit(X[tr], y[tr])
                tp_scores.append(f1_score(y[te], clf.predict(X[te]), average="macro", zero_division=0))

        results = {"RandomForest": (float(np.mean(rf_scores)), float(np.std(rf_scores))),
                   "TabPFN": (float(np.mean(tp_scores)), float(np.std(tp_scores)))}
        add_rows(sink, "TabPFN vs RF", g, me, mo, th, len(tm_tabpfn.FEATS), results)
        print(f"[tabpfn] done {g} {mo} t{th}  RF={np.mean(rf_scores):.3f} TabPFN={np.mean(tp_scores):.3f}")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    sink = []
    run_row1(sink)
    run_row2(sink)
    run_row3(sink)
    run_row4to7(sink)
    run_row8(sink)
    run_row9_10(sink)
    run_row11_12(sink)
    run_row13(sink)
    run_row14(sink)
    run_tabpfn_row(sink)

    long_df = pd.DataFrame(sink)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    long_df.to_csv(LONG_CSV, index=False)
    print(f"\nSaved {len(long_df)} rows -> {LONG_CSV}")

    agg = (long_df.groupby(["experiment", "model"])["macro_f1_mean"]
           .agg(["mean", "std", "count"]).reset_index()
           .rename(columns={"mean": "macro_f1_mean", "std": "macro_f1_std", "count": "n_files"}))
    nfeat = long_df.groupby("experiment")["n_features"].first().reset_index()
    agg = agg.merge(nfeat, on="experiment", how="left")
    agg.to_csv(AGG_CSV, index=False)
    print(f"Saved {len(agg)} rows -> {AGG_CSV}")

    print("\n=== fallback n_splits<5 cases ===")
    if FALLBACK_LOG:
        for tag, min_count, n_splits in FALLBACK_LOG:
            print(f"  {tag}: min_class_count={min_count} -> n_splits={n_splits}")
    else:
        print("  none (all 12 SCC files have min(n_A,n_B) >= 5)")

    print("\n=== skipped rows ===")
    if SKIPPED:
        for name, reason in SKIPPED:
            print(f"  {name}: {reason}")
    else:
        print("  none")


if __name__ == "__main__":
    main()

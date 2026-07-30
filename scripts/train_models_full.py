"""
Full-feature variant (A vs B+C binary) pulling in the XPASS-Simple dataset.

Feature groups (each can be toggled for ablation via GROUPS):
  base   (6)  : original behavioral CSV columns
  eng    (11) : crowd-deviation features (see train_models_enriched.py)
  user   (~22): users.csv demographics + Q1-Q10 survey + domain learn/interest
  emo    (13) : per-user aggregates of 10 emotion dims + median response Time
  qip    (8)  : PCA(8) of 46 handcrafted QIP image-content props, aggregated
                per user over the images they rated

Join notes (verified 100% coverage):
  ratings.sample_file -> QIP.img_file :
      art->QIP_art, fashion->QIP_fashion, scenery->QIP_scenery_video
  users.user_id / ratings.user_id align with classification user_id (0-128).

QIP PCA is fit once on the per-user aggregate (unsupervised, derived from
image content not labels) — no label leakage into CV.

Same 6 models, same actual-ratio class weights, same repeated stratified
5-fold CV as the prior scripts. Runs an ablation: base+eng, then +user,
+emo, +qip cumulatively, plus all. Writes a separate results file.
"""

import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(ROOT, "feature")
LABEL_DIR = os.path.join(ROOT, "label")
XPASS = os.path.join(FEATURE_DIR, "xpass")
RESULTS_CSV = os.path.join(ROOT, "results", "model_comparison_binary_full.csv")

N_SPLITS, N_REPEATS = 5, 5
CLASSES = ["A", "notA"]

GIAA = ["giaa_srocc", "giaa_ccc"]
BASE = ["consistency_mae", "consistency_n_pairs", "early_divergence_mae",
        "early_n_items", "typicality_1", "typicality_0"] + GIAA
ENG = ["n_ratings", "rating_mean", "rating_std", "dev_abs_mean", "dev_signed_mean",
       "z_abs_mean", "z_std", "pic_sd_mean", "pic_nusers_mean",
       "conformity_rate", "user_crowd_corr"]
EMOTIONS = ["Like", "Beautiful", "Distasteful", "Impressed", "Intellectually",
            "Motivated", "Nostalgic", "Sad", "Amused", "Aesthetic"]
EDU_ORD = {"high_school": 1, "vocational": 2, "technical_college": 3,
           "junior_college": 4, "university": 5, "graduate": 6, "博士": 7}
QIP_FILE = {"art": "QIP_art.csv", "fashion": "QIP_fashion.csv",
            "scenery": "QIP_scenery_video.csv"}
N_QIP_PC = 8


def build_eng(genre):
    b = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_behavioral.csv"))
    tier1 = pd.read_csv(os.path.join(FEATURE_DIR, genre, "tier1_features.csv"))
    b = b.merge(tier1[["user_id"] + GIAA], on="user_id", how="left")
    p = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_picture_stats.csv"))
    t = pd.read_csv(os.path.join(FEATURE_DIR, genre, f"{genre}_user_typicality.csv"))
    m = t.merge(p.rename(columns={"mean": "pic_mean", "sd": "pic_sd",
                                  "n_users": "pic_nusers"}), on="sample_id", how="left")
    m["dev_signed"] = m["score"] - m["pic_mean"]
    m["dev_abs"] = m["dev_signed"].abs()
    m["z"] = m["dev_signed"] / m["pic_sd"].replace(0, np.nan)

    def pu(grp):
        corr = (grp["score"].corr(grp["pic_mean"])
                if grp["score"].nunique() > 1 and grp["pic_mean"].nunique() > 1 else 0.0)
        return pd.Series({
            "n_ratings": len(grp), "rating_mean": grp["score"].mean(),
            "rating_std": grp["score"].std(ddof=0), "dev_abs_mean": grp["dev_abs"].mean(),
            "dev_signed_mean": grp["dev_signed"].mean(), "z_abs_mean": grp["z"].abs().mean(),
            "z_std": grp["z"].std(ddof=0), "pic_sd_mean": grp["pic_sd"].mean(),
            "pic_nusers_mean": grp["pic_nusers"].mean(),
            "user_crowd_corr": corr if pd.notna(corr) else 0.0,
        })

    eng = m.groupby("user_id").apply(pu, include_groups=False).reset_index()
    out = b.merge(eng, on="user_id", how="left")
    out["conformity_rate"] = out["typicality_1"] / (
        out["typicality_1"] + out["typicality_0"]).replace(0, np.nan)
    return out[["user_id"] + BASE + ENG]


def build_user():
    u = pd.read_csv(os.path.join(XPASS, "users.csv"))
    u["gender_male"] = (u["gender"] == "male").astype(int)
    u["gender_female"] = (u["gender"] == "female").astype(int)
    u["edu_ord"] = u["edu"].map(EDU_ORD).fillna(5)
    u["nat_JPN"] = (u["nationality"] == "JPN").astype(int)
    u["nat_CHN"] = (u["nationality"] == "CHN").astype(int)
    cols = (["user_id", "age", "gender_male", "gender_female", "edu_ord",
             "nat_JPN", "nat_CHN"] + [f"Q{i}" for i in range(1, 11)]
            + ["art_learn", "art_interest", "fashion_learn", "fashion_interest",
               "photoVideo_learn", "photoVideo_interest"])
    return u[cols], [c for c in cols if c != "user_id"]


def build_emo(genre):
    r = pd.read_csv(os.path.join(XPASS, "ratings.csv"))
    rg = r[r["genre"] == genre]
    agg = rg.groupby("user_id").agg(
        **{f"emo_{e}_mean": (e, "mean") for e in EMOTIONS},
        emo_Aesthetic_std=("Aesthetic", "std"),
        emo_Like_std=("Like", "std"),
        time_median=("Time", "median"),
    ).reset_index()
    cols = [c for c in agg.columns if c != "user_id"]
    return agg, cols


def build_qip(genre):
    r = pd.read_csv(os.path.join(XPASS, "ratings.csv"))
    q = pd.read_csv(os.path.join(XPASS, QIP_FILE[genre]))
    rg = r[r["genre"] == genre][["user_id", "sample_file"]]
    qnum = q.drop(columns=["img_file"]).select_dtypes(include=[np.number])
    q2 = pd.concat([q["img_file"], qnum], axis=1)
    merged = rg.merge(q2, left_on="sample_file", right_on="img_file", how="inner")
    per_user = merged.groupby("user_id")[qnum.columns.tolist()].mean()
    # standardize + PCA(8), unsupervised, fit once
    Z = StandardScaler().fit_transform(per_user.fillna(per_user.mean()).to_numpy())
    pcs = PCA(n_components=N_QIP_PC, random_state=42).fit_transform(Z)
    cols = [f"qip_pc{i+1}" for i in range(N_QIP_PC)]
    out = pd.DataFrame(pcs, columns=cols, index=per_user.index).reset_index()
    return out, cols


def build_full(genre):
    eng = build_eng(genre)
    user_df, user_cols = build_user()
    emo_df, emo_cols = build_emo(genre)
    qip_df, qip_cols = build_qip(genre)
    df = (eng.merge(user_df, on="user_id", how="left")
             .merge(emo_df, on="user_id", how="left")
             .merge(qip_df, on="user_id", how="left"))
    groups = {"base": BASE, "eng": ENG, "user": user_cols, "emo": emo_cols, "qip": qip_cols}
    allcols = BASE + ENG + user_cols + emo_cols + qip_cols
    df[allcols] = df[allcols].fillna(0.0)
    return df, groups


def build_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
        "LogisticRegression": Pipeline([("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=42))]),
        "SVM_RBF": Pipeline([("scale", StandardScaler()),
            ("clf", SVC(kernel="rbf", random_state=42))]),
        "LightGBM": LGBMClassifier(verbose=-1, random_state=42),
        "CatBoost": CatBoostClassifier(verbose=False, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    }


def clone_model(t):
    from sklearn.base import clone
    return clone(t)


def run_cv(X, y, model_name, tmpl):
    macro, pc = [], {0: [], 1: []}
    swn = model_name == "XGBoost"
    for rep in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep)
        for tr, te in skf.split(X, y):
            model = clone_model(tmpl)
            w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr])
            wd = {0: w[0], 1: w[1]}
            if model_name == "CatBoost":
                model.set_params(class_weights=[wd[0], wd[1]])
            elif model_name in ("RandomForest", "LightGBM"):
                model.set_params(class_weight=wd)
            elif model_name in ("LogisticRegression", "SVM_RBF"):
                model.set_params(clf__class_weight=wd)
            if swn:
                model.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            else:
                model.fit(X[tr], y[tr])
            p = model.predict(X[te])
            macro.append(f1_score(y[te], p, average="macro", zero_division=0))
            for c, v in enumerate(f1_score(y[te], p, average=None, labels=[0, 1], zero_division=0)):
                pc[c].append(v)
    return np.mean(macro), np.std(macro), np.mean(pc[0]), np.mean(pc[1])


# cumulative ablation sets
ABLATIONS = {
    "base+eng": ["base", "eng"],
    "+user": ["base", "eng", "user"],
    "+emo": ["base", "eng", "user", "emo"],
    "+qip(all)": ["base", "eng", "user", "emo", "qip"],
}


def load_label_files():
    return sorted(glob.glob(os.path.join(LABEL_DIR, "*", "label_*.csv")))


def parse(path):
    n = os.path.basename(path).replace("label_", "").replace(".csv", "")
    g, me, mo, t = n.split("_")
    return g, me, mo, t.replace("t", "")


def main():
    cache = {}
    results = []
    for lp in [p for p in load_label_files() if parse(p)[1] == "SCC"]:
        g, me, mo, th = parse(lp)
        if g not in cache:
            cache[g] = build_full(g)
        feat_df, groups = cache[g]
        lab = pd.read_csv(lp)
        mg = lab.merge(feat_df, left_on="uid", right_on="user_id", how="inner")
        yb = np.where(mg["label"].to_numpy() == "A", "A", "notA")
        le = LabelEncoder(); le.fit(CLASSES)
        y = le.transform(yb)
        nA, nN = int((yb == "A").sum()), int((yb == "notA").sum())

        for abl_name, gkeys in ABLATIONS.items():
            cols = [c for k in gkeys for c in groups[k]]
            X = mg[cols].to_numpy(dtype=float)
            for mname, tmpl in build_models().items():
                mf, sf, fa, fn = run_cv(X, y, mname, tmpl)
                results.append({"genre": g, "metric": me, "method": mo, "threshold": th,
                                "n_A": nA, "n_notA": nN, "ablation": abl_name,
                                "n_features": len(cols), "model": mname,
                                "macro_f1_mean": mf, "macro_f1_std": sf,
                                "f1_A": fa, "f1_notA": fn})
        print(f"done {g} {me} {mo} t{th}")

    out = pd.DataFrame(results)
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    out.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved {len(out)} rows -> {RESULTS_CSV}")
    print("\n=== avg macroF1 by ablation (best model per file, mean over 24 files) ===")
    for abl in ABLATIONS:
        sub = out[out["ablation"] == abl]
        best = sub.groupby(["genre", "metric", "method", "threshold"])["macro_f1_mean"].max()
        nf = sub["n_features"].iloc[0]
        print(f"  {abl:12s} ({nf:2d} feat): {best.mean():.3f}")


if __name__ == "__main__":
    main()

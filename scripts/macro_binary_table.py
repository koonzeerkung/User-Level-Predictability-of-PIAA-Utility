"""3x3 table: mean macro-F1 +- std, feat_set x model, A vs (B+C).
Pooled over all 12 SCC label sets x 25 folds each (300 folds per cell)."""
import glob, os, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE6 = ["consistency_mae","consistency_n_pairs","early_divergence_mae",
         "early_n_items","typicality_1","typicality_0"]
PIC11 = ["n_ratings","rating_mean","rating_std","dev_abs_mean","dev_signed_mean",
         "z_abs_mean","z_std","pic_sd_mean","pic_nusers_mean","conformity_rate",
         "user_crowd_corr"]
FSETS = {"BASE6":BASE6, "PIC11":PIC11, "FULL17":BASE6+PIC11}
def models():
    return {"RandomForest":RandomForestClassifier(n_estimators=300,class_weight="balanced",random_state=42),
            "XGBoost":XGBClassifier(eval_metric="logloss",random_state=42),
            "CatBoost":CatBoostClassifier(auto_class_weights="Balanced",verbose=False,random_state=42)}

def folds(X,y,name,tmpl):
    sw = name=="XGBoost"; out=[]
    for rep in range(5):
        skf=StratifiedKFold(5,shuffle=True,random_state=rep)
        for tr,te in skf.split(X,y):
            m=clone(tmpl)
            if sw: m.fit(X[tr],y[tr],sample_weight=compute_sample_weight("balanced",y[tr]))
            else: m.fit(X[tr],y[tr])
            out.append(f1_score(y[te],m.predict(X[te]),average="macro",zero_division=0))
    return out

acc={fs:{mn:[] for mn in models()} for fs in FSETS}
for lp in sorted(glob.glob(os.path.join(ROOT,"label","*","label_*_SCC_*.csv"))):
    g=os.path.basename(lp).split("_")[1]
    fdf=pd.read_csv(os.path.join(ROOT,f"{g}_c_features.csv"))
    mg=pd.read_csv(lp).merge(fdf,left_on="uid",right_on="user_id",how="inner")
    y=(mg["label"].to_numpy()=="A").astype(int)
    for fs,cols in FSETS.items():
        X=mg[cols].to_numpy(dtype=float)
        for mn,tmpl in models().items():
            acc[fs][mn]+=folds(X,y,mn,tmpl)

print(f"\nmacro-F1 (A vs B+C), mean +- std over 300 folds\n")
print(f"{'':8s}"+"".join(f"{mn:>16s}" for mn in models()))
for fs in FSETS:
    row=f"{fs:8s}"
    for mn in models():
        v=np.array(acc[fs][mn]); row+=f"   {v.mean():.3f}+-{v.std():.3f}"
    print(row)
print("\ncol/row means:")
for fs in FSETS:
    allv=np.concatenate([acc[fs][mn] for mn in models()])
    print(f"  {fs:8s} {allv.mean():.3f}+-{allv.std():.3f}")

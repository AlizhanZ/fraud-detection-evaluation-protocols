
import os, json, glob, numpy as np, pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC, f1_score, matthews_corrcoef
W = os.environ.get("FD_WORKDIR", "."); P = f"{W}/work/out/preds"
MODELS = ["LR", "DT", "RF", "XGBoost", "LightGBM", "MLP"]
BUDGETS = (0.001, 0.005, 0.01)
COSTS = (1, 5, 10, 25)

def loadfold(ds, proto, k, seed=42):
    z = np.load(f"{P}/{ds}_{proto}_{k}_s{seed}.npz"); meta = json.load(open(f"{P}/{ds}_{proto}_{k}_s{seed}.json"))
    return z, meta

def budget_recall(y, s, q):
    k = max(1, int(round(q * len(y)))); idx = np.argsort(-s, kind="stable")[:k]
    return y[idx].sum() / y.sum(), y[idx].mean()

def cost_thr(yv, sv, av, c):
    # threshold on validation minimising cost: FN costs the amount, every alert (TP or FP) costs c
    o = np.argsort(-sv, kind="stable"); ys, a_s = yv[o], av[o]
    fraud_amt = (ys * a_s); total = fraud_amt.sum()
    caught = np.cumsum(fraud_amt); alerts = np.arange(1, len(ys) + 1)
    cost = (total - caught) + c * alerts
    j = int(np.argmin(np.r_[total, cost]))  # j=0 means flag nothing
    return np.inf if j == 0 else sv[o][j - 1]

def savings(y, s, a, thr, c):
    flag = s >= thr; none = (y * a).sum()
    cost = (y * a * (~flag)).sum() + c * flag.sum()
    return 1 - cost / none

def fold_metrics(ds, proto, k, seed=42, key="t"):
    z, meta = loadfold(ds, proto, k, seed); y, a = z["y_test"], z["a_test"]; rows = []
    for m in MODELS:
        if f"{key}_{m}" not in z: continue
        s = z[f"{key}_{m}"]; yp = (s >= meta[m]["thr"]).astype(int)
        r = dict(ds=ds, proto=proto, fold=k, seed=seed, model=m, n_test=len(y), pos_test=int(y.sum()),
                 ROC_AUC=AUC(y, s), PR_AUC=AP(y, s), F1=f1_score(y, yp), MCC=matthews_corrcoef(y, yp),
                 fit_sec=meta[m]["fit_sec"], infer_ms=meta[m]["infer_ms_per_1k"])
        for q in BUDGETS:
            rec, prec = budget_recall(y, s, q); r[f"Rec@{q*100:g}%"] = rec; r[f"Prec@{q*100:g}%"] = prec
        for c in COSTS:
            thr = cost_thr(z["y_val"], z[f"v_{m}"], z["a_val"], c); r[f"Sav_c{c}"] = savings(y, s, a, thr, c)
        rows.append(r)
    return rows

def all_metrics():
    rows = []
    for f in sorted(glob.glob(f"{P}/*_s*.json")):
        b = os.path.basename(f)[:-5]; ds, proto, k, s = b.split("_"); rows += fold_metrics(ds, proto, int(k), int(s[1:]))
    return pd.DataFrame(rows)

def paired_boot(y, s1, s2, B=2000, seed=42):
    rng = np.random.default_rng(seed); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]; d = []
    for _ in range(B):  # stratified resampling keeps the fraud count fixed
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append(AP(y[i], s1[i]) - AP(y[i], s2[i]))
    d = np.array(d); obs = AP(y, s1) - AP(y, s2)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), min(p, 1.0)

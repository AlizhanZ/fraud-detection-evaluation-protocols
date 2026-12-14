
import os, json, time, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
import lightgbm as lgb, xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
W = os.environ.get("FD_WORKDIR", "."); O = f"{W}/work/out"; P = f"{O}/preds"; os.makedirs(P, exist_ok=True)
NJ = 1
MODELS = ["LR", "DT", "RF", "XGBoost", "LightGBM", "MLP"]

def load(ds):
    if ds == "ULB":
        df = pd.read_parquet(f"{O}/cc.parquet"); t, yc, ac = "Time", "Class", "Amount"
    else:
        df = pd.read_parquet(f"{O}/bs.parquet"); t, yc, ac = "step", "fraud", "amount"
    df = df.sort_values(t, kind="stable").reset_index(drop=True)
    X = df.drop(columns=[t, yc]).astype(np.float32)
    return X, df[yc].values.astype(int), df[ac].values.astype(float), df[t].values

def grid(model, ratio):
    r = float(np.sqrt(ratio))
    return {"LR": [{"C": c} for c in (0.01, 0.1, 1.0)],
            "DT": [{"max_depth": d, "msl": m} for d, m in ((6, 20), (10, 20), (16, 50))],
            "RF": [{"max_depth": d, "msl": 5} for d in (12, None)],
            "XGBoost": [{"max_depth": d, "lr": l, "spw": s} for d, l, s in ((4, .1, 1.), (6, .05, 1.), (6, .05, r))],
            "LightGBM": [{"leaves": a, "lr": b, "mcs": c, "l2": d, "spw": e} for a, b, c, d, e in
                         ((31, .05, 20, 0., 1.), (15, .02, 50, 1., 1.), (31, .05, 100, 5., 1.), (31, .05, 100, 5., r))],
            "MLP": [{"alpha": a} for a in (1e-4, 1e-3)]}[model]

def make(model, p, seed):
    if model == "LR":
        return LogisticRegression(C=p["C"], class_weight="balanced", max_iter=2000, random_state=seed)
    if model == "DT":
        return DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["msl"], class_weight="balanced", random_state=seed)
    if model == "RF":
        return RandomForestClassifier(n_estimators=200, max_depth=p["max_depth"], min_samples_leaf=p["msl"], max_features="sqrt",
                                      class_weight="balanced_subsample", n_jobs=NJ, random_state=seed)
    if model == "XGBoost":
        return xgb.XGBClassifier(n_estimators=400, max_depth=p["max_depth"], learning_rate=p["lr"], subsample=.8, colsample_bytree=.8,
                                 scale_pos_weight=p["spw"], tree_method="hist", eval_metric="aucpr", n_jobs=NJ, random_state=seed)
    if model == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=400, num_leaves=p["leaves"], learning_rate=p["lr"], min_child_samples=p["mcs"],
                                  reg_lambda=p["l2"], subsample=.8, subsample_freq=1, colsample_bytree=.8, scale_pos_weight=p["spw"],
                                  n_jobs=NJ, random_state=seed, verbose=-1)
    if model == "MLP":
        return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=p["alpha"], batch_size=512, learning_rate_init=1e-3, max_iter=60,
                             early_stopping=True, n_iter_no_change=6, random_state=seed)

def prepare(model, Xa, ya, Xbs, seed):
    # scaler fit on training part only; SMOTE (MLP) on training part only
    if model in ("LR", "MLP"):
        sc = StandardScaler().fit(Xa); Xa = sc.transform(Xa); Xbs = [sc.transform(b) for b in Xbs]
    else:
        Xa = Xa.values; Xbs = [b.values for b in Xbs]
    if model == "MLP":
        Xa, ya = SMOTE(sampling_strategy=0.1, random_state=seed).fit_resample(Xa, ya)
    return Xa, ya, Xbs

def best_thr(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[int(np.nanargmax(f1[:-1]))])

def run_fold(X, y, inner, val, test, seed=42, models=MODELS, refit=False, fixed=None):
    out = {"val_scores": {}, "test_scores": {}, "refit_scores": {}, "meta": {}}
    ratio = (y[inner] == 0).sum() / max((y[inner] == 1).sum(), 1)
    Xi, Xv, Xt = X.iloc[inner], X.iloc[val], X.iloc[test]
    for m in models:
        t0 = time.time()
        cands = [fixed[m]] if fixed else grid(m, ratio)
        best = None
        for p in cands:
            Xa, ya, (Xvv, Xtt) = prepare(m, Xi, y[inner], [Xv, Xt], seed)
            t1 = time.time(); mod = make(m, p, seed).fit(Xa, ya); ft = time.time() - t1
            pv = mod.predict_proba(Xvv)[:, 1]; ap = average_precision_score(y[val], pv)
            if best is None or ap > best[0]:
                t2 = time.time(); pt = mod.predict_proba(Xtt)[:, 1]; it = (time.time() - t2) / len(Xtt) * 1e6
                best = (ap, p, pv, pt, ft, it)
        ap, p, pv, pt, ft, it = best
        out["val_scores"][m] = pv.astype(np.float32); out["test_scores"][m] = pt.astype(np.float32)
        meta = {"params": p, "val_pr_auc": float(ap), "thr": best_thr(y[val], pv), "fit_sec": ft, "infer_ms_per_1k": it,
                "total_sec": time.time() - t0}
        if refit:
            tv = np.concatenate([inner, val])
            Xa, ya, (Xtt,) = prepare(m, X.iloc[tv], y[tv], [Xt], seed)
            t1 = time.time(); mod = make(m, p, seed).fit(Xa, ya); meta["refit_fit_sec"] = time.time() - t1
            out["refit_scores"][m] = mod.predict_proba(Xtt)[:, 1].astype(np.float32)
        out["meta"][m] = meta
        print(f"  {m}: val AP={ap:.4f} test AP={average_precision_score(y[test], pt):.4f} params={p} {time.time()-t0:.0f}s", flush=True)
    return out

def save(ds, proto, k, idx, out, y, amt, seed=42):
    inner, val, test = idx
    np.savez_compressed(f"{P}/{ds}_{proto}_{k}_s{seed}.npz", inner_n=len(inner), val=val, test=test,
                        y_val=y[val], y_test=y[test], a_val=amt[val], a_test=amt[test],
                        **{f"v_{m}": s for m, s in out["val_scores"].items()},
                        **{f"t_{m}": s for m, s in out["test_scores"].items()},
                        **{f"r_{m}": s for m, s in out["refit_scores"].items()})
    json.dump(out["meta"], open(f"{P}/{ds}_{proto}_{k}_s{seed}.json", "w"), indent=1, default=str)

def time_blocks(t, nb=6):
    n = len(t); edges = [0]
    for k in range(1, nb):
        i = int(k * n / nb)
        while i < n and i > 0 and t[i] == t[i - 1]: i += 1
        edges.append(i)
    edges.append(n); return edges

def run_all(ds):
    X, y, amt, t = load(ds); n = len(y)
    log = lambda s: print(f"[{ds} {time.strftime('%H:%M:%S')}] {s}", flush=True)
    # (C) temporal holdout 80/20 with validation = last 20% of training (as NIRM-3)
    cut = int(n * .8); v = int(cut * .8)
    idx = (np.arange(0, v), np.arange(v, cut), np.arange(cut, n))
    if not os.path.exists(f"{P}/{ds}_holdout_0_s42.json"):
        log("holdout"); out = run_fold(X, y, *idx, refit=True); save(ds, "holdout", 0, idx, out, y, amt)
    # (B) forward-chaining temporal folds over 6 time blocks
    e = time_blocks(t, 6)
    for i in range(2, 6):
        if os.path.exists(f"{P}/{ds}_temporal_{i-2}_s42.json"): continue
        idx = (np.arange(0, e[i - 1]), np.arange(e[i - 1], e[i]), np.arange(e[i], e[i + 1]))
        log(f"temporal fold {i-2}: inner={len(idx[0])} val={len(idx[1])} test={len(idx[2])} pos_test={y[idx[2]].sum()}")
        out = run_fold(X, y, *idx); save(ds, "temporal", i - 2, idx, out, y, amt)
    # (A) random stratified 5-fold CV, validation = stratified random 20% of the training part
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(skf.split(np.zeros(n), y)):
        if os.path.exists(f"{P}/{ds}_random_{k}_s42.json"): continue
        inner, val = train_test_split(tr, test_size=.2, stratify=y[tr], random_state=42)
        idx = (np.sort(inner), np.sort(val), te)
        log(f"random fold {k}"); out = run_fold(X, y, *idx); save(ds, "random", k, idx, out, y, amt)
    # seeds on holdout for stochastic models (params fixed to seed-42 tuning)
    meta = json.load(open(f"{P}/{ds}_holdout_0_s42.json"))
    fixed = {m: meta[m]["params"] for m in MODELS}
    cut = int(n * .8); v = int(cut * .8)
    idx = (np.arange(0, v), np.arange(v, cut), np.arange(cut, n))
    for s in (1, 2):
        if os.path.exists(f"{P}/{ds}_holdout_0_s{s}.json"): continue
        log(f"seed {s}"); out = run_fold(X, y, *idx, seed=s, models=["RF", "XGBoost", "LightGBM", "MLP"], fixed=fixed)
        save(ds, "holdout", 0, idx, out, y, amt, seed=s)
    log("DONE")

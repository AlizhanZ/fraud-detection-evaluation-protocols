"""Stratified paired bootstrap of PR-AUC differences on the hold-out test set (Table V)."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as AP

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fd_analysis.py")).read())


def ap_prep(y, s):
    o = np.argsort(-s, kind="stable"); ss = s[o]
    ends = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]
    return o, ends


def ap_w(y, o, ends, w):
    yw = y[o] * w[o]; nw = w[o]
    ctp = np.cumsum(yw)[ends]; cn = np.cumsum(nw)[ends]
    tp_g = np.diff(np.r_[0, ctp]); prec = ctp / np.maximum(cn, 1e-12)
    return (tp_g * prec).sum() / ctp[-1]


B = 2000; rows = []
for ds in ("ULB", "BankSim1"):
    z, meta = loadfold(ds, "holdout", 0); y = z["y_test"].astype(float)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    prep = {m: ap_prep(y, z[f"t_{m}"]) for m in MODELS}
    rng = np.random.default_rng(42); mat = np.zeros((B, len(MODELS)))
    for b in range(B):
        w = np.zeros(len(y))
        w[pos] = np.bincount(rng.integers(0, len(pos), len(pos)), minlength=len(pos))
        w[neg] = np.bincount(rng.integers(0, len(neg), len(neg)), minlength=len(neg))
        mat[b] = [ap_w(y, *prep[m], w) for m in MODELS]
    obs = np.array([AP(y, z[f"t_{m}"]) for m in MODELS]); best = int(np.argmax(obs))
    for i, m in enumerate(MODELS):
        for j, kind in ((best, "vs_best"), (MODELS.index("LR"), "vs_LR")):
            if i == j:
                continue
            d = mat[:, i] - mat[:, j]
            rows.append(dict(ds=ds, model=m, ref=MODELS[j], kind=kind, ap=obs[i], diff=obs[i] - obs[j],
                             lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                             p=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
pd.DataFrame(rows).to_csv("bootstrap_holdout.csv", index=False)
print(pd.DataFrame(rows).round(4))

"""Summaries of the review experiments (fd_revision.py). Run from the results folder.

control: on each forward-chaining test block, PR-AUC of the model trained on past data only (P2)
versus the model trained on an equal-sized random sample of all other blocks (ctrl_random). Both are
scored on the same test rows, so a stratified paired bootstrap of the difference is valid. Folds 0-2
can draw later data; fold 3 has none and serves as a negative control.
nohour: PR-AUC of the three protocols on ULB without the hour-of-day feature.
decomposition: P1 restricted to P2's test period. Writes revision_control.csv, revision_decomposition.csv
and revision_nohour.csv.
"""
import os

import numpy as np
import pandas as pd

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fd_analysis.py")).read())
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fd_stats.py")).read())

B = 1000
rng = np.random.default_rng(7)
rows = []
for ds in ("ULB", "BankSim1"):
    groups = {"with later data (folds 0-2)": [0, 1, 2], "no later data (fold 3)": [3]}
    for gname, ks in groups.items():
        obs = np.zeros((len(ks), len(MODELS), 2)); acc = np.zeros((B, len(MODELS)))
        for a, k in enumerate(ks):
            zt, _ = loadfold(ds, "temporal", k); zr, _ = loadfold(ds, "ctrl_random", k)
            y = zt["y_test"].astype(float); assert np.array_equal(zt["test"], zr["test"])
            pt = {m: ap_prep(y, zt[f"t_{m}"]) for m in MODELS}; pr = {m: ap_prep(y, zr[f"t_{m}"]) for m in MODELS}
            ones = np.ones(len(y))
            obs[a, :, 0] = [ap_w(y, *pt[m], ones) for m in MODELS]; obs[a, :, 1] = [ap_w(y, *pr[m], ones) for m in MODELS]
            for b in range(B):
                w = weights(y, rng); acc[b] += [ap_w(y, *pr[m], w) - ap_w(y, *pt[m], w) for m in MODELS]
        acc /= len(ks); o = obs.mean(0)
        ps = [ptwo(acc[:, i]) for i in range(len(MODELS))]
        for i, m in enumerate(MODELS):
            rows.append(dict(ds=ds, group=gname, model=m, ap_past_only=o[i, 0], ap_random_sample=o[i, 1],
                             diff=o[i, 1] - o[i, 0], lo=np.percentile(acc[:, i], 2.5), hi=np.percentile(acc[:, i], 97.5),
                             p=ps[i]))
    sub = [r for r in rows if r["ds"] == ds]
    for r, pa in zip(sub, holm([r["p"] for r in sub])): r["p_holm"] = pa
pd.DataFrame(rows).to_csv("revision_control.csv", index=False)

# decomposition: P1 on all test rows, on blocks 0-1 only, on P2's test period (blocks 2-5); control; P2
dec = []
for ds in ("ULB", "BankSim1"):
    lo = loadfold(ds, "temporal", 0)[0]["test"].min(); hi = loadfold(ds, "temporal", 3)[0]["test"].max()
    acc = {k: np.zeros(len(MODELS)) for k in ("P1_all", "P1_blocks_0_1", "P1_on_P2_period")}
    for k in range(5):
        z, _ = loadfold(ds, "random", k); te = z["test"]; y = z["y_test"].astype(float); msk = (te >= lo) & (te <= hi)
        for i, m in enumerate(MODELS):
            s = z[f"t_{m}"]
            for key, mm in (("P1_all", np.ones(len(y), bool)), ("P1_blocks_0_1", ~msk), ("P1_on_P2_period", msk)):
                acc[key][i] += ap_w(y[mm], *ap_prep(y[mm], s[mm]), np.ones(mm.sum())) / 5
    for proto, key in (("ctrl_random", "ctrl_random_sample"), ("temporal", "P2_past_only")):
        acc[key] = np.mean([[ap_w(z["y_test"].astype(float), *ap_prep(z["y_test"].astype(float), z[f"t_{m}"]), np.ones(len(z["y_test"])))
                             for m in MODELS] for z in (loadfold(ds, proto, k)[0] for k in range(4))], axis=0)
    for i, m in enumerate(MODELS):
        dec.append(dict(ds=ds, model=m, **{k: v[i] for k, v in acc.items()}))
pd.DataFrame(dec).to_csv("revision_decomposition.csv", index=False)
print(pd.DataFrame(dec).round(3).to_string(index=False))

nh = []
for proto, nf in (("random", 5), ("temporal", 4), ("holdout", 1)):
    for k in range(nf):
        for tag in ("", "_nohour"):
            z, _ = loadfold("ULB", proto + tag, k); y = z["y_test"].astype(float); ones = np.ones(len(y))
            for m in MODELS:
                nh.append(dict(proto=proto, hour=("without" if tag else "with"), fold=k, model=m,
                               pr_auc=ap_w(y, *ap_prep(y, z[f"t_{m}"]), ones)))
nh = pd.DataFrame(nh).groupby(["proto", "hour", "model"]).pr_auc.mean().unstack(["proto", "hour"])
nh.to_csv("revision_nohour.csv")
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(4).to_string(index=False)); print(nh.round(3))

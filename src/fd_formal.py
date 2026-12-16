"""Formal tests added in review (December 2026). Run from the results folder after fd_final.py.

1. Ranking uncertainty per protocol: stratified bootstrap of the test rows of every fold (B = 1000);
   for each resample, PR-AUC averaged over folds, then the ranking. Gives P(model ranked first)
   and a 95% interval for Kendall's tau-b between protocol rankings.
2. Fold-to-fold agreement within a protocol, and a permutation test that shuffles the protocol
   labels of the nine folds (P1 and P2) to ask whether tau between P1 and P2 is lower than chance.
3. Change in each model's gap to LR between P1 and P2 (difference-in-differences), and P1 minus P2
   optimism per model, with bootstrap intervals and Holm-adjusted p-values.
4. All 15 pairwise PR-AUC differences on the hold-out split, averaging the stochastic models over
   seeds 42, 1 and 2, with Holm-adjusted p-values.
Writes formal_*.csv to the current folder.
"""
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fd_analysis.py")).read())


exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fd_stats.py")).read())


B = 1000
NFOLD = {"random": 5, "temporal": 4}
rank_rows, tau_rows, gap_rows, pair_rows, agree_rows = [], [], [], [], []
for ds in ("ULB", "BankSim1"):
    rng = np.random.default_rng(42)
    boot = {}   # proto -> B x models mean AP over folds
    fold_ap = {}  # (proto, k) -> observed AP per model
    for proto, nf in NFOLD.items():
        acc = np.zeros((B, len(MODELS)))
        for k in range(nf):
            z, _ = loadfold(ds, proto, k); y = z["y_test"].astype(float)
            prep = {m: ap_prep(y, z[f"t_{m}"]) for m in MODELS}
            ones = np.ones(len(y)); fold_ap[(proto, k)] = np.array([ap_w(y, *prep[m], ones) for m in MODELS])
            for b in range(B):
                w = weights(y, rng); acc[b] += [ap_w(y, *prep[m], w) for m in MODELS]
        boot[proto] = acc / nf
    obs = {p: np.mean([fold_ap[(p, k)] for k in range(nf)], axis=0) for p, nf in NFOLD.items()}
    # 1. probability of rank 1 and tau interval
    for proto in NFOLD:
        first = np.bincount(boot[proto].argmax(1), minlength=len(MODELS)) / B
        for i, m in enumerate(MODELS):
            rank_rows.append(dict(ds=ds, proto=proto, model=m, pr_auc=obs[proto][i], p_first=first[i]))
    tb = np.array([kendalltau(boot["random"][b], boot["temporal"][b])[0] for b in range(B)])
    t_obs = kendalltau(obs["random"], obs["temporal"])[0]
    # 2. within-protocol fold agreement and label permutation test
    folds = [("random", k) for k in range(5)] + [("temporal", k) for k in range(4)]
    within = {p: np.mean([kendalltau(fold_ap[a], fold_ap[b])[0] for a, b in itertools.combinations([f for f in folds if f[0] == p], 2)])
              for p in NFOLD}
    perm = []
    for c in itertools.combinations(range(9), 5):
        g1 = np.mean([fold_ap[folds[i]] for i in c], axis=0)
        g2 = np.mean([fold_ap[folds[i]] for i in range(9) if i not in c], axis=0)
        perm.append(kendalltau(g1, g2)[0])
    perm = np.array(perm); p_perm = (perm <= t_obs + 1e-12).mean()
    tau_rows.append(dict(ds=ds, tau_P1_P2=t_obs, lo=np.percentile(tb, 2.5), hi=np.percentile(tb, 97.5),
                         within_P1=within["random"], within_P2=within["temporal"], p_perm=p_perm, n_perm=len(perm)))
    # 3. optimism and change of gap to LR between protocols
    L = MODELS.index("LR"); tests = []
    for i, m in enumerate(MODELS):
        d_opt = boot["random"][:, i] - boot["temporal"][:, i]
        tests.append(("optimism", m, obs["random"][i] - obs["temporal"][i], d_opt))
        if i != L:
            d_gap = (boot["random"][:, i] - boot["random"][:, L]) - (boot["temporal"][:, i] - boot["temporal"][:, L])
            tests.append(("gap_change_vs_LR", m, (obs["random"][i] - obs["random"][L]) - (obs["temporal"][i] - obs["temporal"][L]), d_gap))
    for kind in ("optimism", "gap_change_vs_LR"):
        sub = [t for t in tests if t[0] == kind]; ps = [ptwo(t[3]) for t in sub]
        for t, p, pa in zip(sub, ps, holm(ps)):
            gap_rows.append(dict(ds=ds, kind=kind, model=t[1], est=t[2], lo=np.percentile(t[3], 2.5),
                                 hi=np.percentile(t[3], 97.5), p=p, p_holm=pa))
    # 4. hold-out pairwise, stochastic models averaged over seeds
    z0, _ = loadfold(ds, "holdout", 0, seed=42); y = z0["y_test"].astype(float)
    scores = {m: [z0[f"t_{m}"]] for m in MODELS}
    for s in (1, 2):
        zs, _ = loadfold(ds, "holdout", 0, seed=s)
        for m in MODELS:
            if f"t_{m}" in zs.files: scores[m].append(zs[f"t_{m}"])
    prep = {m: [ap_prep(y, s) for s in scores[m]] for m in MODELS}
    ones = np.ones(len(y)); obs_h = np.array([np.mean([ap_w(y, *pp, ones) for pp in prep[m]]) for m in MODELS])
    mat = np.zeros((B, len(MODELS)))
    for b in range(B):
        w = weights(y, rng); mat[b] = [np.mean([ap_w(y, *pp, w) for pp in prep[m]]) for m in MODELS]
    pairs = list(itertools.combinations(range(len(MODELS)), 2))
    ds_rows = []
    for i, j in pairs:
        d = mat[:, i] - mat[:, j]
        ds_rows.append(dict(ds=ds, a=MODELS[i], b=MODELS[j], ap_a=obs_h[i], ap_b=obs_h[j], diff=obs_h[i] - obs_h[j],
                            lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=ptwo(d), n_seeds_a=len(prep[MODELS[i]]),
                            n_seeds_b=len(prep[MODELS[j]])))
    for r, pa in zip(ds_rows, holm([r["p"] for r in ds_rows])): r["p_holm"] = pa
    pair_rows += ds_rows

pd.DataFrame(rank_rows).to_csv("formal_rank_first.csv", index=False)
pd.DataFrame(tau_rows).to_csv("formal_tau.csv", index=False)
pd.DataFrame(gap_rows).to_csv("formal_protocol_gaps.csv", index=False)
pd.DataFrame(pair_rows).to_csv("formal_holdout_pairs.csv", index=False)
pd.set_option("display.width", 200)
for f in ("formal_rank_first", "formal_tau", "formal_protocol_gaps", "formal_holdout_pairs"):
    print(f); print(pd.read_csv(f + ".csv").round(4).to_string(index=False))

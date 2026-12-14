
import os, json, numpy as np, pandas as pd
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fd_analysis.py")).read())
df = all_metrics()
df.to_csv("fold_metrics.csv", index=False)
main = df[df.seed == 42]
PROTO = {"random": "Random CV", "temporal": "Temporal", "holdout": "Hold-out"}
METS = ["ROC_AUC", "PR_AUC", "MCC", "Rec@0.5%", "Sav_c5"]
summ = main.groupby(["ds", "proto", "model"])[METS + ["F1", "Rec@0.1%", "Rec@1%", "Sav_c1", "Sav_c10", "Sav_c25", "fit_sec", "infer_ms"]].agg(["mean", "std"])
summ.to_csv("summary_by_protocol.csv")
# rankings (1 = best) per ds x proto x metric, on fold means
rk = []
for (ds, pr), g in main.groupby(["ds", "proto"]):
    mean = g.groupby("model")[METS].mean()
    for m in METS:
        r = mean[m].rank(ascending=False, method="min")
        for mod, v in r.items(): rk.append(dict(ds=ds, proto=pr, metric=m, model=mod, rank=int(v), value=mean.loc[mod, m]))
rk = pd.DataFrame(rk); rk.to_csv("rankings.csv", index=False)
# Kendall tau vs reference (temporal, PR_AUC)
taus = []
for ds in ("ULB", "BankSim1"):
    ref = rk[(rk.ds == ds) & (rk.proto == "temporal") & (rk.metric == "PR_AUC")].set_index("model")["value"].reindex(MODELS)
    for pr in PROTO:
        for m in METS:
            v = rk[(rk.ds == ds) & (rk.proto == pr) & (rk.metric == m)].set_index("model")["value"].reindex(MODELS)
            t, p = kendalltau(ref.values, v.values)
            best = v.idxmax()
            taus.append(dict(ds=ds, proto=pr, metric=m, tau=t, p=p, best=best))
taus = pd.DataFrame(taus); taus.to_csv("kendall_tau.csv", index=False)
# optimism of random CV over temporal (PR-AUC)
opt = main[main.proto.isin(["random", "temporal"])].groupby(["ds", "model", "proto"]).PR_AUC.mean().unstack()
opt["optimism"] = opt["random"] - opt["temporal"]; opt.to_csv("optimism.csv")
# the paired bootstrap of Table V is in fd_bootstrap.py
# temporal folds: how many folds each model beats LR in PR-AUC
wins = main[main.proto == "temporal"].pivot_table(index=["ds", "fold"], columns="model", values="PR_AUC")
winc = {ds: {m: int((wins.loc[ds][m] > wins.loc[ds]["LR"]).sum()) for m in MODELS if m != "LR"} for ds in ("ULB", "BankSim1")}
json.dump(winc, open("temporal_wins_vs_LR.json", "w"), indent=1)
# seeds on hold-out
sd = df[(df.proto == "holdout") & df.model.isin(["RF", "XGBoost", "LightGBM", "MLP"])].groupby(["ds", "model"]).PR_AUC.agg(["mean", "std", "count"])
sd.to_csv("seed_variability.csv")
print(taus.pivot_table(index=["ds", "proto"], columns="metric", values="tau").round(2))
print(taus.pivot_table(index=["ds", "proto"], columns="metric", values="best", aggfunc="first"))
print(opt.round(3)); print(bt.round(3)); print(winc); print(sd.round(4))

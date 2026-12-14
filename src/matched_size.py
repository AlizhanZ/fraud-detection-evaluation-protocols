"""Random CV (P1) versus temporal splits with a similar training share (Section IV-A).

P1 trains on 64% of the data; the hold-out P3 also trains on 64% (in time order), and the last
forward-chaining fold of P2 trains on blocks 0-3 (about 67%). Reads results/fold_metrics.csv.
Usage: python matched_size.py [path to fold_metrics.csv]
"""
import sys
from pathlib import Path

import pandas as pd

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "fold_metrics.csv"
f = pd.read_csv(src)
f = f[f.seed == 42]
p1 = f[f.proto == "random"].groupby(["ds", "model"]).PR_AUC.mean()
p2 = f[f.proto == "temporal"].groupby(["ds", "model"]).PR_AUC.mean()
p3 = f[f.proto == "holdout"].groupby(["ds", "model"]).PR_AUC.mean()
last = f[(f.proto == "temporal") & (f.fold == f[f.proto == "temporal"].fold.max())].set_index(["ds", "model"]).PR_AUC
out = pd.DataFrame({"P1_random": p1, "P2_temporal_mean": p2, "P2_last_fold": last, "P3_holdout": p3})
out["P1_minus_P2_mean"] = out.P1_random - out.P2_temporal_mean
out["P1_minus_P2_last_fold"] = out.P1_random - out.P2_last_fold
out["P1_minus_P3"] = out.P1_random - out.P3_holdout
out = out.round(4)
dst = src.parent / "matched_training_size.csv"
out.to_csv(dst)
print(out)

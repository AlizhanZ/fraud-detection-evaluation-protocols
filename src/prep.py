"""Preprocessing of ULB creditcard.csv and BankSim1 bs140513_032310.csv (identical to NIRM-3).

Usage: python prep.py <folder with the two CSV files>
Writes $FD_WORKDIR/work/out/cc.parquet, bs.parquet and prep_stats.json
(set FD_WORKDIR to any working folder).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

D = sys.argv[1]
O = os.path.join(os.environ.get("FD_WORKDIR", "."), "work", "out")
os.makedirs(O, exist_ok=True)
stats = {}

cc = pd.read_csv(f"{D}/creditcard.csv")
s = {"rows_raw": len(cc), "fraud_raw": int(cc.Class.sum())}
dup = cc.duplicated().sum()
cc = cc.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
cc["Hour"] = (cc["Time"] // 3600) % 24
cc["LogAmount"] = np.log1p(cc["Amount"])
s.update(duplicates=int(dup), rows=len(cc), fraud=int(cc.Class.sum()), fraud_rate=float(cc.Class.mean()),
         n_features=cc.shape[1] - 2)
stats["ULB"] = s
cc.to_parquet(f"{O}/cc.parquet")

bs = pd.read_csv(f"{D}/bs140513_032310.csv", quotechar="'")
for c in bs.select_dtypes("object"):
    bs[c] = bs[c].str.strip("'")
s = {"rows_raw": len(bs), "fraud_raw": int(bs.fraud.sum())}
bs = bs.drop_duplicates().drop(columns=["zipcodeOri", "zipMerchant"]).sort_values(["step"], kind="stable").reset_index(drop=True)
bs["age"] = bs["age"].replace("U", "7").astype(int)
bs["gender"] = bs["gender"].map({"M": 0, "F": 1, "E": 2, "U": 3}).fillna(3).astype(int)
bs["log_amount"] = np.log1p(bs["amount"])
g = bs.groupby("customer")["amount"]            # behavioural features from PREVIOUS transactions only
bs["cust_txn_count"] = g.cumcount()
prev = g.cumsum() - bs["amount"]
bs["cust_mean_amount"] = (prev / bs["cust_txn_count"].replace(0, np.nan)).fillna(bs["amount"])
bs["amount_to_cust_mean"] = bs["amount"] / bs["cust_mean_amount"].clip(lower=0.01)
bs = pd.get_dummies(bs, columns=["category", "merchant"], dtype=np.uint8).drop(columns=["customer"])
s.update(rows=len(bs), fraud=int(bs.fraud.sum()), fraud_rate=float(bs.fraud.mean()), n_features=bs.shape[1] - 2)
stats["BankSim1"] = s
bs.to_parquet(f"{O}/bs.parquet")
json.dump(stats, open(f"{O}/prep_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))

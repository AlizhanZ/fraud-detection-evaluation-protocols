"""Additional experiments requested in review (December 2026).

1. nohour  (ULB only): the three protocols re-run without the hour-of-day feature. ULB covers only
   48 hours, so early temporal folds may test on hours never seen in training.
2. control (both datasets): for each forward-chaining test block i (the P2 test sets), train on an
   equal-sized random sample drawn from ALL other blocks, past and future, with train and validation
   sizes equal to those of P2. Compared with P2 on the identical test block, this isolates the use of
   later data from test-period difficulty and training-set size. For the last block there is no later
   data, so that fold is a negative control.

Usage: python src/fd_revision.py nohour            (ULB, about 35 min on one CPU thread)
       python src/fd_revision.py control ULB|BankSim1 [seed]
Predictions go to $FD_WORKDIR/work/out/preds with protocol names random_nohour, temporal_nohour,
holdout_nohour and ctrl_random (seed in the file name).
"""
import os
import sys

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fd_lib.py")).read())


def run_nohour():
    ds = "ULB"
    X, y, amt, t = load(ds); n = len(y)
    X = X.drop(columns=[c for c in X.columns if c.lower() == "hour"])
    print("features:", X.shape[1], flush=True)
    cut = int(n * .8); v = int(cut * .8)
    idx = (np.arange(0, v), np.arange(v, cut), np.arange(cut, n))
    if not os.path.exists(f"{P}/{ds}_holdout_nohour_0_s42.json"):
        out = run_fold(X, y, *idx); save(ds, "holdout_nohour", 0, idx, out, y, amt)
    e = time_blocks(t, 6)
    for i in range(2, 6):
        if os.path.exists(f"{P}/{ds}_temporal_nohour_{i-2}_s42.json"): continue
        idx = (np.arange(0, e[i - 1]), np.arange(e[i - 1], e[i]), np.arange(e[i], e[i + 1]))
        out = run_fold(X, y, *idx); save(ds, "temporal_nohour", i - 2, idx, out, y, amt)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(skf.split(np.zeros(n), y)):
        if os.path.exists(f"{P}/{ds}_random_nohour_{k}_s42.json"): continue
        inner, val = train_test_split(tr, test_size=.2, stratify=y[tr], random_state=42)
        out = run_fold(X, y, np.sort(inner), np.sort(val), te); save(ds, "random_nohour", k, (np.sort(inner), np.sort(val), te), out, y, amt)
    print("DONE nohour", flush=True)


def run_control(ds, seed=42):
    X, y, amt, t = load(ds); n = len(y)
    e = time_blocks(t, 6)
    rng = np.random.default_rng(seed)
    for i in range(2, 6):
        f = f"{P}/{ds}_ctrl_random_{i-2}_s{seed}.json"
        if os.path.exists(f): continue
        test = np.arange(e[i], e[i + 1])
        n_inner, n_val = e[i - 1], e[i] - e[i - 1]
        pool = np.setdiff1d(np.arange(n), test)
        # stratified draw of n_inner + n_val rows from all non-test rows (past and future)
        if n_inner + n_val >= len(pool):
            take = pool
        else:
            take = train_test_split(pool, train_size=n_inner + n_val, stratify=y[pool], random_state=int(rng.integers(1e9)))[0]
        inner, val = train_test_split(take, test_size=n_val, stratify=y[take], random_state=int(rng.integers(1e9)))
        inner, val = np.sort(inner), np.sort(val)
        later = int((take > test.max()).sum())
        print(f"[{ds}] control fold {i-2}: inner={len(inner)} val={len(val)} test={len(test)} rows after test block={later}", flush=True)
        out = run_fold(X, y, inner, val, test, seed=seed); save(ds, "ctrl_random", i - 2, (inner, val, test), out, y, amt, seed=seed)
    print("DONE control", ds, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "nohour":
        run_nohour()
    else:
        run_control(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 42)

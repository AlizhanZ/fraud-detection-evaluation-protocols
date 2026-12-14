"""Run all protocols, models and seeds for one dataset.

Usage: python src/run_experiments.py ULB      (about 45 min on one CPU thread)
       python src/run_experiments.py BankSim1 (about 35 min on one CPU thread)
Requires src/prep.py to have been run first. Fold predictions go to $FD_WORKDIR/work/out/preds.
"""
import os
import sys

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fd_lib.py")).read())
run_all(sys.argv[1])

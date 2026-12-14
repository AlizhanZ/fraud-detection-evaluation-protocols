"""Draw Figures 1-3 of the paper from results/fold_metrics.csv.

Usage: python src/make_figures.py [results folder] [output folder]
Defaults: results/ and figures/ next to src/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 8, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "axes.titleweight": "regular",
    "savefig.dpi": 400, "savefig.bbox": "tight",
})

df = pd.read_csv(RES / "fold_metrics.csv")
main = df[df.seed == 42]
M = ["LR", "DT", "RF", "XGBoost", "LightGBM", "MLP"]

# ---------- Fig. 1: validation protocols (schematic, no data) ----------
C = {"train": "#9DB7D5", "val": "#F2C46D", "test": "#C0504D", "unused": "#ECECEC"}
fig, ax = plt.subplots(figsize=(3.2, 1.65))
ax.set_xlim(-0.05, 6.05); ax.set_ylim(-0.8, 6.45); ax.axis("off")
H = 0.5


def row(y, segs):
    for x0, w, k in segs:
        ax.add_patch(mp.Rectangle((x0, y), w, H, facecolor=C[k], edgecolor="white", lw=0.6))


def lab(y, s):
    ax.text(0, y, s, va="bottom", ha="left", fontsize=8)


lab(5.35 + H + 0.06, "P1  Random stratified 5-fold CV (shuffled)")
cols = np.random.default_rng(3).permutation(["train"] * 30 + ["val"] * 8 + ["test"] * 10)
row(5.35, [(i * 6 / 48, 6 / 48, k) for i, k in enumerate(cols)])
lab(4.3, "P2  Forward-chaining temporal validation (4 folds)")
for j, i in enumerate(range(2, 6)):
    row(3.65 - j * 0.62, [(b, 1, "train") for b in range(i - 1)] + [(i - 1, 1, "val"), (i, 1, "test")]
        + [(b, 1, "unused") for b in range(i + 1, 6)])
lab(-0.05 + H + 0.06, "P3  Temporal hold-out (64 / 16 / 20%)")
row(-0.05, [(0, 3.84, "train"), (3.84, 0.96, "val"), (4.8, 1.2, "test")])
ax.annotate("", xy=(6.0, -0.45), xytext=(4.95, -0.45), arrowprops=dict(arrowstyle="->", lw=0.7, color="#555"))
ax.text(4.9, -0.45, "time", ha="right", va="center", fontsize=8, color="#555")
hs = [mp.Patch(facecolor=C[k], label=l) for k, l in
      (("train", "train"), ("val", "validation"), ("test", "test"), ("unused", "not used"))]
ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4, handlelength=1.0, columnspacing=0.8)
fig.savefig(OUT / "fig1_protocols.png"); plt.close(fig)

# ---------- Fig. 2: random CV (P1) vs temporal (P2) PR-AUC ----------
order = ["DT", "LR", "MLP", "RF", "XGBoost", "LightGBM"]  # same order in both panels
fig, axs = plt.subplots(1, 2, figsize=(2.85, 1.85), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, ds, lim, tk in zip(axs, ("ULB", "BankSim1"), ((0.55, 0.88), (0.79, 0.95)),
                           ([0.6, 0.7, 0.8], [0.80, 0.85, 0.90, 0.95])):
    s = main[main.ds == ds].groupby(["model", "proto"]).PR_AUC.mean().unstack()
    for i, m in enumerate(order):
        a, b = s.loc[m, "random"], s.loc[m, "temporal"]
        ax.plot([a, b], [i, i], color="#b0b0b0", lw=1.2, zorder=1)
        ax.scatter(b, i, s=18, color="#2b6cb0", zorder=3, label="temporal (P2)" if i == 0 else None)
        ax.scatter(a, i, s=18, facecolor="white", edgecolor="#c05621", lw=1.1, zorder=3,
                   label="random CV (P1)" if i == 0 else None)
    ax.set_xlim(*lim); ax.set_xticks(tk); ax.set_title(ds, loc="left"); ax.margins(y=0.08)
axs[1].set_xticklabels(["0.80", "", "0.90", ""])
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order)
axs[1].tick_params(labelleft=False)
fig.supxlabel("PR-AUC (mean over test folds)", fontsize=8, y=-0.05)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=2,
           handletextpad=0.2)
fig.savefig(OUT / "fig2_random_vs_temporal.png"); plt.close(fig)

# ---------- Fig. 3: amount-weighted savings vs review cost (P2) ----------
CS = [1, 5, 10, 25]
col = {"LR": "#7f7f7f", "DT": "#c7c7c7", "RF": "#2f855a", "XGBoost": "#2b6cb0", "LightGBM": "#805ad5",
       "MLP": "#c05621"}
fig, axs = plt.subplots(1, 2, figsize=(3.0, 1.7), gridspec_kw={"wspace": 0.5})
for ax, ds in zip(axs, ("ULB", "BankSim1")):
    s = main[(main.ds == ds) & (main.proto == "temporal")].groupby("model")[[f"Sav_c{c}" for c in CS]].mean()
    for m in M:
        ax.plot(CS, s.loc[m].values, marker="o", ms=2.5, lw=1.0, color=col[m], label=m)
    ax.set_xscale("log"); ax.set_xticks(CS); ax.set_xticklabels([str(c) for c in CS]); ax.minorticks_off()
    ax.set_xlabel("Review cost per alert, c"); ax.set_title(ds, loc="left"); ax.margins(0.05)
axs[0].set_ylabel("Savings (P2)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3,
           handlelength=1.2, columnspacing=0.8, handletextpad=0.3)
fig.savefig(OUT / "fig3_savings_vs_cost.png"); plt.close(fig)
print("figures written to", OUT)

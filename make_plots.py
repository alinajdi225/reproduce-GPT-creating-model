"""
Make the README charts from the sweep output.

  python make_plots.py      # reads results.csv + sweep.log, writes plots/*.png
"""

import csv
import os
import re

import matplotlib.pyplot as plt

TRAIN_C, VAL_C = "#f47230", "#257de0"   # orange = train, blue = validation
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True,
})

os.makedirs("plots", exist_ok=True)

with open("results.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# ---------------------------------------------------------------- sweep chart
panels = [("heads", "n_head", "Number of heads"),
          ("layers", "n_layer", "Number of layers"),
          ("embd", "n_embd", "Embedding size")]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, (sweep, key, label) in zip(axes, panels):
    rs = [r for r in rows if r["sweep"] == sweep]
    x = list(range(len(rs)))
    tr = [float(r["train_loss"]) for r in rs]
    va = [float(r["val_loss"]) for r in rs]
    ax.plot(x, tr, color=TRAIN_C, lw=2, marker="o", ms=7, mec="white", mew=1.5)
    ax.plot(x, va, color=VAL_C, lw=2, marker="o", ms=7, mec="white", mew=1.5)
    best = min(range(len(va)), key=va.__getitem__)
    ax.annotate(f"{va[best]:.3f}", (x[best], va[best]), textcoords="offset points",
                xytext=(0, 8), ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, [r[key] for r in rs])
    ax.set_xlabel(label)
    ax.set_title(f"Varying {label.lower()}", color=INK, loc="left", fontsize=11)
    # direct labels on the first panel stand in for a legend
    if sweep == "heads":
        ax.text(x[-1] + 0.15, va[-1], "val", color=MUTED, va="center", fontsize=9)
        ax.text(x[-1] + 0.15, tr[-1], "train", color=MUTED, va="center", fontsize=9)
        ax.set_xlim(-0.3, x[-1] + 0.9)
axes[0].set_ylabel("Cross-entropy loss (lower is better)")
fig.legend(handles=axes[0].lines, labels=["train loss", "validation loss"],
           loc="upper right", frameon=False, ncol=2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("plots/sweep_results.png", dpi=150)
plt.close(fig)

# ------------------------------------------- training curves, embedding sweep
# sweep.log lists runs in order; each starts with a "device=" line.
runs, cur = [], None
with open("sweep.log", encoding="utf-8", errors="replace") as f:
    for line in f:
        m = re.search(r"layers=(\d+) heads=(\d+) embd=(\d+)", line)
        if line.startswith("device=") and m:
            cur = {"cfg": tuple(map(int, m.groups())), "step": [], "val": []}
            runs.append(cur)
        m = re.match(r"step\s+(\d+) \| train ([\d.]+) \| val ([\d.]+)", line)
        if m and cur:
            cur["step"].append(int(m.group(1)))
            cur["val"].append(float(m.group(3)))

embd_runs = runs[-3:]   # the embedding sweep is the last one in the log
colors = ["#84b9f3", "#2370cd", "#0e3d7e"]   # one blue, light -> dark = small -> large
fig, ax = plt.subplots(figsize=(7, 4))
for r, c in zip(embd_runs, colors):
    ax.plot(r["step"], r["val"], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5)
    ax.text(r["step"][-1] + 40, r["val"][-1], f"n_embd={r['cfg'][2]}",
            color=INK, va="center", fontsize=9)
ax.set_xlim(0, embd_runs[0]["step"][-1] * 1.22)
ax.set_ylim(top=min(max(r["val"]) for r in embd_runs) + 0.3)
ax.set_xlabel("Training step")
ax.set_ylabel("Validation loss")
ax.set_title("Validation loss during training (4 layers, 4 heads)",
             color=INK, loc="left", fontsize=11)
fig.tight_layout()
fig.savefig("plots/embd_training_curves.png", dpi=150)
plt.close(fig)

print("Wrote plots/sweep_results.png and plots/embd_training_curves.png")

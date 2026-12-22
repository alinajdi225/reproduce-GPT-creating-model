"""
Hyperparameter experiments for the GPT in gpt.py.

Runs three sweeps, each changing one thing while holding the rest fixed:
  1. number of heads   (n_layer=4, n_embd=128)
  2. number of layers  (n_head=4,  n_embd=128)
  3. embedding size    (n_layer=4, n_head=4)  -- bigger sizes need more RAM/GPU

Usage:
  python sweep.py                 # all sweeps
  python sweep.py --only heads    # one sweep
  python sweep.py --iters 500     # quicker, rougher runs
  python sweep.py --big           # adds n_embd 384 / 512 to the embedding sweep
"""

import argparse
import csv

import torch

from gpt import train


def sweeps(big):
    embd = [64, 128, 256] + ([384, 512] if big else [])
    return {
        "heads":  [dict(n_layer=4, n_head=h, n_embd=128) for h in (1, 2, 4, 8, 16)],
        "layers": [dict(n_layer=l, n_head=4, n_embd=128) for l in (1, 2, 4, 6, 8)],
        "embd":   [dict(n_layer=4, n_head=4, n_embd=e) for e in embd],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["heads", "layers", "embd"])
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--big", action="store_true", help="include larger embedding sizes")
    a = p.parse_args()

    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)} ({gb:.1f} GB)")
    else:
        print("No GPU found: running on CPU (use --iters 500 to keep it quick).")

    results = []
    for name, runs in sweeps(a.big).items():
        if a.only and name != a.only:
            continue
        print(f"\n===== sweep: {name} =====")
        for cfg in runs:
            r = train(**cfg, max_iters=a.iters, eval_interval=max(1, a.iters // 4),
                      sample_tokens=200)
            r["sweep"] = name
            results.append(r)

    cols = ["sweep", "n_layer", "n_head", "n_embd", "params_M", "train_loss", "val_loss", "time_s"]
    print("\n" + " | ".join(f"{c:>10}" for c in cols))
    for r in results:
        print(" | ".join(f"{r[c]:>10.3f}" if isinstance(r[c], float) else f"{r[c]:>10}" for c in cols))

    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["sample"])
        w.writeheader()
        w.writerows(results)
    print("\nSaved results.csv")

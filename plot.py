"""
Plot learning curves from one or more runs.

    python -m eval.plot runs/dqn_random_sparse_s0 runs/dqn_heuristic_sparse_s0
Saves learning_curves.png in the current folder.
"""

import csv
import os
import sys

import matplotlib.pyplot as plt


def load(run_dir):
    with open(os.path.join(run_dir, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    vs_r = [float(r["win_vs_random"]) for r in rows]
    vs_h = [float(r["win_vs_heuristic"]) for r in rows]
    return steps, vs_r, vs_h


def main(run_dirs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for d in run_dirs:
        steps, vs_r, vs_h = load(d)
        name = os.path.basename(d.rstrip("/"))
        axes[0].plot(steps, vs_r, label=name)
        axes[1].plot(steps, vs_h, label=name)
    for ax, title in zip(axes, ["Win rate vs random", "Win rate vs heuristic"]):
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel("environment steps")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("win rate")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("learning_curves.png", dpi=150)
    print("saved learning_curves.png")


if __name__ == "__main__":
    main(sys.argv[1:])

"""
Summarise runs across seeds: groups runs/<config>_s<seed> by <config> and reports
mean ± std of the FINAL performance (average of the last K evaluations of each run).

    python -m eval.summarize runs/*            # prints a table + saves summary.csv
    python -m eval.summarize runs/* --last 5

Also draws summary_curves.png: mean learning curve per config with a ±1 std band.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict

import numpy as np


def load_log(run_dir):
    path = os.path.join(run_dir, "log.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return {
        "step": np.array([int(r["step"]) for r in rows]),
        "vs_r": np.array([float(r["win_vs_random"]) for r in rows]),
        "vs_h": np.array([float(r["win_vs_heuristic"]) for r in rows]),
    }


def config_name(run_dir):
    name = os.path.basename(run_dir.rstrip("/"))
    return re.sub(r"_s\d+$", "", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--last", type=int, default=5, help="evaluations averaged per run")
    ap.add_argument("--min-steps", type=int, default=50_000, help="skip short (smoke-test) runs")
    args = ap.parse_args()

    groups = defaultdict(list)
    for d in args.runs:
        log = load_log(d)
        if log is None or log["step"][-1] < args.min_steps:
            continue
        groups[config_name(d)].append((d, log))

    rows = []
    for cfg, runs in sorted(groups.items()):
        fr = [log["vs_r"][-args.last:].mean() for _, log in runs]
        fh = [log["vs_h"][-args.last:].mean() for _, log in runs]
        rows.append((cfg, len(runs), np.mean(fr), np.std(fr), np.mean(fh), np.std(fh)))
    rows.sort(key=lambda r: -r[4])

    print(f"{'config':<36} {'seeds':>5}  {'vs random':>15}  {'vs heuristic':>15}")
    for cfg, n, mr, sr, mh, sh in rows:
        print(f"{cfg:<36} {n:>5}  {mr:6.3f} ± {sr:5.3f}  {mh:6.3f} ± {sh:5.3f}")
    with open("summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "seeds", "vs_random_mean", "vs_random_std",
                    "vs_heuristic_mean", "vs_heuristic_std"])
        for r in rows:
            w.writerow([r[0], r[1]] + [round(float(x), 4) for x in r[2:]])

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for cfg, runs in sorted(groups.items()):
        n = min(len(log["step"]) for _, log in runs)
        steps = runs[0][1]["step"][:n]
        for ax, key in zip(axes, ("vs_r", "vs_h")):
            Y = np.stack([log[key][:n] for _, log in runs])
            m, s = Y.mean(0), Y.std(0)
            line, = ax.plot(steps, m, label=f"{cfg} (n={len(runs)})")
            if len(runs) > 1:
                ax.fill_between(steps, m - s, m + s, color=line.get_color(), alpha=0.15)
    for ax, title in zip(axes, ("Win rate vs random", "Win rate vs heuristic")):
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel("agent decisions (environment steps)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("win rate (200 eval games)")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig("summary_curves.png", dpi=150)
    print("saved summary.csv and summary_curves.png")


if __name__ == "__main__":
    main()

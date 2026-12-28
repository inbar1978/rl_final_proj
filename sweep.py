"""
Hyperparameter sweep for the PPO fine-tuning stage (imitation -> RL).

Every configuration starts from the SAME imitation model (runs/bc_heuristic), trains
for the same short budget, and is then evaluated on the SAME seeded games, so the
only difference between rows is the hyperparameters.

    python -m training.sweep                 # full sweep (~2 hours on a laptop)
    python -m training.sweep --steps 20000   # quick smoke test (results meaningless)

Part A: grid over learning rate x entropy coefficient (3 x 3 = 9 runs).
Part B: one-factor-at-a-time around the default (lr=1e-4, ent=0.005):
        clip epsilon in {0.1, 0.3}, GAE lambda in {0.90, 0.99}, epochs in {2, 8}.

Outputs: sweep_results.csv, sweep_heatmap.png, runs/sweep_*/
The evaluation uses model.pt (the final weights), not best.pt, so that selecting the
best checkpoint on noisy 200-game evaluations does not bias the comparison.
"""

from __future__ import annotations

import argparse
import csv
import math
import os

from agents.baselines import HeuristicAgent, RandomAgent
from eval.agents_io import load_agent
from eval.evaluate import match
from training.train_ppo import parse_args as ppo_args, train as ppo_train

DEFAULT = dict(lr=1e-4, ent=0.005, clip=0.2, lam=0.95, epochs=4)
GRID_LR = [3e-5, 1e-4, 3e-4]
GRID_ENT = [0.001, 0.005, 0.02]
ONE_FACTOR = [("clip", 0.1), ("clip", 0.3), ("lam", 0.90), ("lam", 0.99), ("epochs", 2), ("epochs", 8)]


def configs():
    out = []
    for lr in GRID_LR:
        for ent in GRID_ENT:
            out.append(("grid", dict(DEFAULT, lr=lr, ent=ent)))
    for key, val in ONE_FACTOR:
        out.append((f"{key}", dict(DEFAULT, **{key: val})))
    return out


def run_name(c):
    return f"sweep_lr{c['lr']:g}_ent{c['ent']:g}_clip{c['clip']:g}_lam{c['lam']:g}_ep{c['epochs']}"


def ci(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n)


def evaluate(run_dir, games):
    agent = load_agent(run_dir, "model")
    agent.deterministic = True
    vh = match(agent, HeuristicAgent(3), games, seed=80_000)["win_rate"]
    vr = match(agent, RandomAgent(9), games, seed=70_000)["win_rate"]
    return vh, vr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-run", default="runs/bc_heuristic")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--games", type=int, default=1000, help="evaluation games per opponent")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_csv = "sweep_results.csv"
    done = {}
    if os.path.exists(out_csv):  # resume: skip configurations that are already finished
        with open(out_csv) as f:
            for row in csv.DictReader(f):
                done[row["run"]] = row
    fields = ["part", "run", "lr", "ent", "clip", "lam", "epochs",
              "vs_heuristic", "ci_heuristic", "vs_random", "ci_random"]

    rows = list(done.values())
    for part, c in configs():
        name = run_name(c)
        if name in done:
            print(f"skip {name} (already in {out_csv})")
            continue
        print(f"\n=== {part}: {name} ===")
        ppo_train(ppo_args([
            "--init-run", args.init_run, "--run-name", name,
            "--opponent", "league", "--reward", "potential", "--arch", "embed",
            "--steps", str(args.steps), "--lr", str(c["lr"]), "--ent-coef", str(c["ent"]),
            "--clip", str(c["clip"]), "--lam", str(c["lam"]), "--epochs", str(c["epochs"]),
            "--p-heuristic", "0.5", "--p-random", "0.1",
            "--eval-every", str(max(args.steps // 4, 1000)), "--seed", str(args.seed),
        ]))
        vh, vr = evaluate(os.path.join("runs", name), args.games)
        row = dict(part=part, run=name, **c,
                   vs_heuristic=f"{vh:.3f}", ci_heuristic=f"{ci(vh, args.games):.3f}",
                   vs_random=f"{vr:.3f}", ci_random=f"{ci(vr, args.games):.3f}")
        rows.append(row)
        with open(out_csv, "w", newline="") as f:  # rewrite after every run
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"-> vs heuristic {vh:.3f} ± {ci(vh, args.games):.3f}, vs random {vr:.3f}")

    print(f"\n{'part':<7} {'lr':>7} {'ent':>6} {'clip':>5} {'lam':>5} {'ep':>3} {'vs heur':>9} {'vs rand':>9}")
    for r in sorted(rows, key=lambda r: -float(r["vs_heuristic"])):
        print(f"{r['part']:<7} {float(r['lr']):>7g} {float(r['ent']):>6g} {float(r['clip']):>5g} "
              f"{float(r['lam']):>5g} {int(r['epochs']):>3} {float(r['vs_heuristic']):>9.3f} "
              f"{float(r['vs_random']):>9.3f}")
    heatmap(rows)


def heatmap(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed - skipping sweep_heatmap.png")
        return
    grid = np.full((len(GRID_LR), len(GRID_ENT)), np.nan)
    for r in rows:
        if r["part"] != "grid":
            continue
        i = GRID_LR.index(float(r["lr"])) if float(r["lr"]) in GRID_LR else None
        j = GRID_ENT.index(float(r["ent"])) if float(r["ent"]) in GRID_ENT else None
        if i is not None and j is not None:
            grid[i, j] = 100 * float(r["vs_heuristic"])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(grid, cmap="Blues", vmin=np.nanmin(grid) - 5, vmax=np.nanmax(grid) + 2)
    ax.set_xticks(range(len(GRID_ENT)), [f"{e:g}" for e in GRID_ENT])
    ax.set_yticks(range(len(GRID_LR)), [f"{l:g}" for l in GRID_LR])
    ax.set_xlabel("entropy coefficient")
    ax.set_ylabel("learning rate")
    ax.set_title("Win rate vs heuristic after 200K PPO steps (%)")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center",
                        color="white" if grid[i, j] > np.nanmean(grid) else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig("sweep_heatmap.png", dpi=150)
    print("saved sweep_heatmap.png")


if __name__ == "__main__":
    main()

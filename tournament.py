"""
Round-robin tournament between all trained agents + the baselines, with Elo ratings.

    python -m eval.tournament runs/dqn_embed_mixed_potential_s0 runs/ppo_long --games 400
    python -m eval.tournament runs/*  --games 200        # every run folder

Every pair plays `--games` games (seats alternate). Elo is fitted with the
Bradley-Terry model (maximum likelihood), anchored so that Random = 1000.
Outputs: tournament_results.csv (pairwise win rates), tournament_elo.csv,
tournament_heatmap.png.
"""

from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np

from agents.baselines import HeuristicAgent, RandomAgent
from eval.evaluate import match


def fit_elo(names, wins, games, iters=2000):
    """Bradley-Terry MLE via the MM algorithm. wins[i][j] = games i won vs j."""
    n = len(names)
    p = np.ones(n)
    W = wins.sum(1)
    for _ in range(iters):
        new = np.zeros(n)
        for i in range(n):
            denom = sum(games[i][j] / (p[i] + p[j]) for j in range(n) if j != i and games[i][j])
            new[i] = W[i] / denom if denom > 0 else p[i]
        new = np.maximum(new, 1e-9)
        new /= np.exp(np.mean(np.log(new)))
        if np.allclose(new, p, rtol=1e-10):
            break
        p = new
    elo = 400 * np.log10(p)
    anchor = names.index("Random") if "Random" in names else 0
    return elo - elo[anchor] + 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="run folders with best.pt / model.pt")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--which", default="best", choices=["best", "model"])
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--ppo-greedy", action="store_true",
                    help="also add a deterministic (argmax) copy of every PPO agent")
    args = ap.parse_args()

    agents = {"Random": RandomAgent(0), "Heuristic": HeuristicAgent(0)}
    for d in args.runs:
        if not os.path.isdir(d) or not (os.path.exists(os.path.join(d, "best.pt"))
                                        or os.path.exists(os.path.join(d, "model.pt"))):
            continue
        from eval.agents_io import load_agent
        name = os.path.basename(d.rstrip("/"))
        agents[name] = load_agent(d, args.which)
        if args.ppo_greedy and hasattr(agents[name], "deterministic"):
            greedy = load_agent(d, args.which)
            greedy.deterministic = True
            agents[name + "[greedy]"] = greedy
    names = list(agents)
    n = len(names)
    wins = np.zeros((n, n))
    games = np.zeros((n, n))
    print(f"{n} agents, {n * (n - 1) // 2} pairs x {args.games} games")
    for i in range(n):
        for j in range(i + 1, n):
            r = match(agents[names[i]], agents[names[j]], args.games, seed=args.seed + 1000 * i + j)
            wins[i][j], wins[j][i] = r["wins"], r["losses"]
            # draws count as half a win each
            wins[i][j] += r["draws"] / 2
            wins[j][i] += r["draws"] / 2
            games[i][j] = games[j][i] = args.games
            print(f"  {names[i]:>32} vs {names[j]:<32} {r['win_rate']:.3f}")

    elo = fit_elo(names, wins, games)
    order = np.argsort(-elo)
    print("\nElo ranking (Random = 1000):")
    with open("tournament_elo.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "agent", "elo", "avg_win_rate"])
        for rank, i in enumerate(order, 1):
            avg = wins[i].sum() / games[i].sum()
            print(f"  {rank:>2}. {names[i]:<34} {elo[i]:7.0f}   (avg win rate {avg:.3f})")
            w.writerow([rank, names[i], round(float(elo[i]), 1), round(float(avg), 4)])
    with open("tournament_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_vs_col"] + names)
        for i in range(n):
            w.writerow([names[i]] + [round(wins[i][j] / games[i][j], 3) if games[i][j] else ""
                                     for j in range(n)])
    try:
        import matplotlib.pyplot as plt
        ordered = [names[i] for i in order]
        M = np.array([[wins[i][j] / games[i][j] if games[i][j] else np.nan for j in order]
                      for i in order])
        fig, ax = plt.subplots(figsize=(1.1 * n + 3, 1.0 * n + 2))
        im = ax.imshow(M, cmap="RdBu", vmin=0, vmax=1)
        ax.set_xticks(range(n)); ax.set_xticklabels(ordered, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(n)); ax.set_yticklabels(ordered, fontsize=8)
        for a in range(n):
            for b in range(n):
                if not math.isnan(M[a, b]):
                    ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title("Win rate of row agent vs column agent")
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.tight_layout()
        fig.savefig("tournament_heatmap.png", dpi=150)
        print("\nsaved tournament_elo.csv, tournament_results.csv, tournament_heatmap.png")
    except ImportError:
        print("\nsaved tournament_elo.csv, tournament_results.csv (matplotlib missing: no heatmap)")


if __name__ == "__main__":
    main()

"""
Fair comparison on the SAME games: every agent plays the same 2000 seeded games
against the random agent and against the heuristic agent.

    python -m eval.compare runs/ppo_bc runs/ppo_bc2 --games 2000

Prints a table (with 95% confidence intervals) that includes the heuristic itself
as a row, so "vs random" can be compared directly.
"""

from __future__ import annotations

import argparse
import math
import os

from agents.baselines import HeuristicAgent, RandomAgent
from eval.evaluate import match


def ci(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--which", default="best", choices=["best", "model"])
    args = ap.parse_args()
    n = args.games

    rows = []
    h = HeuristicAgent(3)
    r = match(h, RandomAgent(9), n, seed=70_000)["win_rate"]
    rows.append(("Heuristic", r, None))
    for run in args.runs:
        from eval.agents_io import load_agent
        agent = load_agent(run, args.which)
        if hasattr(agent, "deterministic"):
            agent.deterministic = True
        vr = match(agent, RandomAgent(9), n, seed=70_000)["win_rate"]
        vh = match(agent, HeuristicAgent(3), n, seed=80_000)["win_rate"]
        rows.append((os.path.basename(run.rstrip("/")), vr, vh))

    print(f"\n{'agent':<22} {'vs random':>16} {'vs heuristic':>16}   ({n} games each, same seeds)")
    for name, vr, vh in rows:
        h_txt = "-" if vh is None else f"{vh:.3f} ± {ci(vh, n):.3f}"
        print(f"{name:<22} {vr:.3f} ± {ci(vr, n):.3f}   {h_txt:>16}")


if __name__ == "__main__":
    main()

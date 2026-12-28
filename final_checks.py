"""
Extra checks requested in the final review (no training except none here):

  1. First-player / seat advantage: win rates split by who starts, on the SAME seeded
     games as eval/compare.py (so the totals reproduce the report: 72.9% / 85.4% / 88.0%).
  2. Imitation accuracy on HELD-OUT GAMES: the imitation model (runs/bc_heuristic) is
     tested on 500 brand-new heuristic games whose seeds were never used anywhere else
     (the validation split during training was per decision, not per game).

    python -m eval.final_checks            # ~5 minutes; writes final_checks.csv
"""
import csv
import math
import random

import numpy as np

from agents.baselines import HeuristicAgent, RandomAgent
from env.hanamikoji import HanamikojiGame
from eval.evaluate import play_game


def ci(p, n):
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)


def seat_match(agent_a, agent_b, n_games, seed):
    """Same schedule as eval.evaluate.match; also splits A's results by who started."""
    game = HanamikojiGame()
    res = {"all": [0, 0], "A starts": [0, 0], "B starts": [0, 0]}
    for i in range(n_games):
        a_seat, start = i % 2, (i // 2) % 2
        agents = [None, None]
        agents[a_seat], agents[1 - a_seat] = agent_a, agent_b
        s = play_game(game, agents, seed=seed + i, starting_player=start)
        win = int(s.winner == a_seat)
        for k in ("all", "A starts" if start == a_seat else "B starts"):
            res[k][0] += win
            res[k][1] += 1
    return {k: (w / n, n) for k, (w, n) in res.items()}


def main():
    from eval.agents_io import load_agent
    rows = []

    print("=== 1. seat / first-player advantage (2,000 games each, same seeds as compare.py) ===")
    final = load_agent("runs/ppo_bc_long", "best")
    final.deterministic = True
    pairs = [("Random vs Random", RandomAgent(1), RandomAgent(2), 10_000, 0),
             ("Heuristic vs Random", HeuristicAgent(3), RandomAgent(9), 2_000, 70_000),
             ("Final agent vs Random", final, RandomAgent(9), 2_000, 70_000),
             ("Final agent vs Heuristic", final, HeuristicAgent(3), 2_000, 80_000)]
    for name, a, b, n, seed in pairs:
        r = seat_match(a, b, n, seed)
        line = " | ".join(f"{k}: {p:.3f} ± {ci(p, m):.3f} (n={m})" for k, (p, m) in r.items())
        print(f"{name:<26} {line}")
        for k, (p, m) in r.items():
            rows.append(["seat", name, k, round(p, 4), round(ci(p, m), 4), m])

    print("\n=== 2. imitation accuracy on 500 held-out games ===")
    import torch
    from training.beat_heuristic import generate
    obs, masks, acts, _ = generate(500, 0.99, seed=7)   # game seeds 7*1_000_003+i: unused elsewhere
    bc = load_agent("runs/bc_heuristic", "model")
    bc.net.eval()
    with torch.no_grad():
        logits, _ = bc.net(torch.as_tensor(obs), torch.as_tensor(masks))
    acc = float((logits.argmax(-1).numpy() == acts).mean())
    print(f"same move as the heuristic on held-out games: {acc:.3f} ± {ci(acc, len(acts)):.3f} "
          f"({len(acts)} decisions, 500 games)")
    rows.append(["bc_heldout", "imitation vs heuristic moves", "500 new games", round(acc, 4),
                 round(ci(acc, len(acts)), 4), len(acts)])

    with open("final_checks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check", "what", "subset", "value", "ci95", "n"])
        w.writerows(rows)
    print("\nsaved final_checks.csv")


if __name__ == "__main__":
    main()

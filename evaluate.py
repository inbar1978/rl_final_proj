"""
Play a match between two agents and report win rates with a 95% confidence interval.

Usage:
    python -m eval.evaluate --a heuristic --b random --games 2000
"""

from __future__ import annotations

import argparse
import math
import time

from agents.baselines import HeuristicAgent, RandomAgent
from env.hanamikoji import HanamikojiGame

AGENTS = {"random": RandomAgent, "heuristic": HeuristicAgent}


def play_game(game, agents, seed, starting_player):
    game.reset(seed=seed, starting_player=starting_player)
    while not game.state.done:
        p = game.state.current_player
        game.step(agents[p].act(game, p))
    return game.state


def match(agent_a, agent_b, n_games=1000, seed=0):
    """Agent A vs agent B, alternating seats. Returns stats from A's point of view."""
    game = HanamikojiGame()
    wins = losses = draws = 0
    rounds = 0
    for i in range(n_games):
        a_seat = i % 2
        agents = [None, None]
        agents[a_seat], agents[1 - a_seat] = agent_a, agent_b
        s = play_game(game, agents, seed=seed + i, starting_player=(i // 2) % 2)
        rounds += s.round_num
        if s.winner is None:
            draws += 1
        elif s.winner == a_seat:
            wins += 1
        else:
            losses += 1
    p = wins / n_games
    ci = 1.96 * math.sqrt(p * (1 - p) / n_games)
    return {"win_rate": p, "ci95": ci, "wins": wins, "losses": losses, "draws": draws,
            "avg_rounds": rounds / n_games}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="heuristic", choices=AGENTS)
    ap.add_argument("--b", default="random", choices=AGENTS)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t = time.time()
    r = match(AGENTS[args.a](seed=1), AGENTS[args.b](seed=2), args.games, args.seed)
    print(f"{args.a} vs {args.b}: win rate {r['win_rate']:.3f} ± {r['ci95']:.3f} "
          f"(W/L/D {r['wins']}/{r['losses']}/{r['draws']}), avg rounds {r['avg_rounds']:.2f}, "
          f"{time.time() - t:.1f}s")

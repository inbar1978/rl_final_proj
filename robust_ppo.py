"""
Make PPO harder to exploit: "exploiters in the league" (in the spirit of AlphaStar / PSRO).

The exploitability test showed that a fresh agent trained only against ppo_long beats it
84-89% of the time. Here we repeat two steps:
  1. train a best response (exploiter) against the current PPO agent,
  2. continue training the PPO agent with all exploiters found so far kept in its league,
     plus a higher entropy bonus so its policy stays mixed.
Finally we measure exploitability again with a NEW exploiter, and the standard win rates.

    python -m training.robust_ppo --iters 2 --ppo-steps 300000 --br-steps 200000   # ~45 min

Uses the exploiters already trained by eval.exploit (runs/br_vs_ppo_long_*) when present.
Results: robust_results.csv and the printed table.
"""

from __future__ import annotations

import argparse
import csv
import math
import os

from agents.baselines import HeuristicAgent, RandomAgent
from eval.agents_io import load_agent
from eval.evaluate import match
from training import train_dqn, train_ppo


def train_exploiter(target_run, name, steps, seed, greedy=False):
    argv = ["--arch", "embed", "--reward", "potential", "--steps", str(steps),
            "--opponent-run", target_run, "--run-name", name, "--seed", str(seed),
            "--eval-every", str(max(10_000, steps // 5)), "--eval-games", "100"]
    if greedy:
        argv.append("--opponent-greedy")
    print(f"\n=== exploiter {name} vs {target_run} ===")
    train_dqn.train(train_dqn.parse_args(argv))
    return os.path.join("runs", name)


def exploitability(target_run, steps, seed, greedy, games=1000):
    name = f"br_final_vs_{os.path.basename(target_run)}_{'greedy' if greedy else 'stochastic'}"
    br_run = train_exploiter(target_run, name, steps, seed + 100, greedy)
    br = load_agent(br_run, "model")
    tgt = load_agent(target_run, "best")      # same weights the exploiter trained against
    tgt.deterministic = greedy
    r = match(br, tgt, games, seed=4242)
    return r["win_rate"], 1.96 * math.sqrt(r["win_rate"] * (1 - r["win_rate"]) / games)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="runs/ppo_long")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--ppo-steps", type=int, default=300_000)
    ap.add_argument("--br-steps", type=int, default=200_000)
    ap.add_argument("--ent-coef", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    exploiters = [d for d in ("runs/br_vs_ppo_long_stochastic_s0", "runs/br_vs_ppo_long_greedy_s0")
                  if os.path.exists(os.path.join(d, "model.pt"))]
    current = args.start
    for it in range(1, args.iters + 1):
        if it > 1 or not exploiters:
            exploiters.append(train_exploiter(current, f"br_iter{it}_vs_{os.path.basename(current)}",
                                              args.br_steps, args.seed + it))
        name = f"ppo_robust_{it}"
        argv = ["--opponent", "league", "--reward", "potential", "--arch", "embed",
                "--steps", str(args.ppo_steps), "--init-run", current, "--run-name", name,
                "--ent-coef", str(args.ent_coef), "--seed", str(args.seed + it),
                "--eval-every", "50000", "--eval-games", "200"]
        for e in exploiters:
            argv += ["--fixed-opponent", e]
        print(f"\n=== PPO iteration {it}: league holds {len(exploiters)} exploiters ===")
        train_ppo.train(train_ppo.parse_args(argv))
        current = os.path.join("runs", name)

    rows = []
    for label, run in (("ppo_long (before)", args.start), (f"{os.path.basename(current)} (after)", current)):
        agent = load_agent(run, "best")
        for greedy in (False, True):
            agent.deterministic = greedy
            vr = match(agent, RandomAgent(1), 1000, seed=31)["win_rate"]
            vh = match(agent, HeuristicAgent(1), 1000, seed=32)["win_rate"]
            rows.append([label, "greedy" if greedy else "stochastic", vr, vh])
    exp = {}
    for greedy in (False, True):
        exp[greedy] = exploitability(current, args.br_steps, args.seed, greedy)

    print("\n=== results (1000 games each) ===")
    print(f"{'agent':<28} {'mode':<11} {'vs random':>9} {'vs heuristic':>12}")
    for a, m, vr, vh in rows:
        print(f"{a:<28} {m:<11} {vr:9.3f} {vh:12.3f}")
    print("\nexploitability of the robust agent (a NEW exploiter trained against it):")
    for greedy, (wr, ci) in exp.items():
        print(f"  {'greedy' if greedy else 'stochastic':<11} {wr:.3f} ± {ci:.3f}"
              f"   (before: {'0.835' if greedy else '0.889'})")
    with open("robust_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "mode", "win_vs_random", "win_vs_heuristic", "exploited_by_new_br", "ci95"])
        for a, m, vr, vh in rows:
            e = exp[m == "greedy"] if "after" in a else (None, None)
            w.writerow([a, m, round(vr, 4), round(vh, 4),
                        None if e[0] is None else round(e[0], 4), None if e[1] is None else round(e[1], 4)])
    print("saved robust_results.csv")


if __name__ == "__main__":
    main()

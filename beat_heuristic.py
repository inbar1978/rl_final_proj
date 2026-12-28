"""
"Imitate, then improve" (the AlphaGo recipe) to beat the heuristic agent.

  1. Data: play games with the heuristic agent and record every decision it makes
     (observation, legal-action mask, chosen action, final outcome).
  2. Imitation (behaviour cloning): train the PPO actor-critic to predict the heuristic's
     move (cross-entropy) and the value of the position (MSE to the shaped return).
     The network now plays roughly like the heuristic, but from what it LEARNED.
  3. Reinforcement learning: continue with PPO, mostly against the heuristic plus the
     league, so the agent improves on the strategy it imitated and learns to exploit
     the heuristic's weaknesses.
  4. Evaluation: 2000 games vs the heuristic and vs random, before and after RL.

    python -m training.beat_heuristic --games 20000 --ppo-steps 1000000     # ~45-60 min
    python -m training.beat_heuristic --games 300 --bc-epochs 1 --ppo-steps 4096   # smoke test

Outputs: runs/bc_heuristic (after imitation), runs/ppo_bc (after RL), beat_heuristic.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np

from agents.baselines import HeuristicAgent, RandomAgent, evaluate
from env.hanamikoji import N_ACTIONS, TOTAL_CHARM, HanamikojiGame
from eval.evaluate import match


# --------------------------------------------------------------------------- 1. data
def potential(game, p, coef=0.5):
    """Same Phi(s) as HanamikojiEnv.potential, from player p's point of view."""
    s = game.state
    mine = list(s.sides[p])
    if s.secret[p] is not None:
        mine[s.secret[p]] += 1
    return coef * evaluate(mine, s.sides[1 - p], s.markers, p) / TOTAL_CHARM


def generate(n_games, gamma, seed):
    rng = random.Random(seed)
    heur = HeuristicAgent(seed)
    rand = RandomAgent(seed + 1)
    game = HanamikojiGame()
    obs, masks, acts, targets = [], [], [], []
    t0 = time.time()
    for i in range(n_games):
        # 70% heuristic vs heuristic, 30% heuristic vs random (more varied positions)
        vs_random = rng.random() < 0.3
        game.reset(seed=seed * 1_000_003 + i, starting_player=rng.randint(0, 1))
        rand_seat = rng.randint(0, 1) if vs_random else None
        records = {0: [], 1: []}          # per player: (obs, mask, action, phi)
        while not game.state.done:
            p = game.state.current_player
            if p == rand_seat:
                a = rand.act(game, p)
            else:
                a = heur.act(game, p)
                records[p].append((game.observation(p), game.action_mask(), a, potential(game, p)))
            game.step(a)
        w = game.state.winner
        for p in (0, 1):
            z = 0.0 if w is None else (1.0 if w == p else -1.0)
            n = len(records[p])
            for k, (o, m, a, phi) in enumerate(records[p]):
                remaining = n - k                     # decisions left incl. this one
                obs.append(o); masks.append(m); acts.append(a)
                targets.append(gamma ** (remaining - 1) * z - phi)   # shaped return (telescoped)
        if (i + 1) % max(1, n_games // 10) == 0:
            print(f"  data: {i + 1}/{n_games} games, {len(acts)} decisions, {time.time() - t0:.0f}s")
    return (np.asarray(obs, np.float32), np.asarray(masks, bool),
            np.asarray(acts, np.int64), np.asarray(targets, np.float32))


# ---------------------------------------------------------------------- 2. imitation
def behaviour_clone(data, epochs, lr, seed, out_dir):
    import torch
    import torch.nn.functional as F
    from agents.ppo import PPOAgent

    obs, masks, acts, targets = data
    agent = PPOAgent(arch="embed", hidden=256, seed=seed)
    net = agent.net
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(acts)
    idx = np.random.RandomState(seed).permutation(n)
    n_val = max(1, n // 20)
    val, tr = idx[:n_val], idx[n_val:]
    O, M, A, T = (torch.as_tensor(x) for x in (obs, masks, acts, targets))
    for ep in range(1, epochs + 1):
        net.train()
        perm = np.random.permutation(tr)
        tot, cnt = 0.0, 0
        for s in range(0, len(perm), 512):
            b = torch.as_tensor(perm[s:s + 512])
            logits, v = net(O[b], M[b])
            loss = F.cross_entropy(logits, A[b]) + 0.5 * F.mse_loss(v, T[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.item()) * len(b); cnt += len(b)
        net.eval()
        with torch.no_grad():
            vb = torch.as_tensor(val)
            logits, v = net(O[vb], M[vb])
            acc = float((logits.argmax(-1) == A[vb]).float().mean())
            vmse = float(F.mse_loss(v, T[vb]))
        print(f"  imitation epoch {ep}/{epochs}: loss {tot / cnt:.3f} | "
              f"val accuracy (same move as heuristic) {acc:.3f} | val value-MSE {vmse:.3f}")
    os.makedirs(out_dir, exist_ok=True)
    agent.save(os.path.join(out_dir, "model.pt"))
    agent.save(os.path.join(out_dir, "best.pt"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"algo": "ppo", "arch": "embed", "hidden": 256, "bc_epochs": epochs,
                   "bc_samples": int(n)}, f, indent=2)
    return acc


# ------------------------------------------------------------------------- 4. eval
def evaluate_run(run, games, label, which="model"):
    from eval.agents_io import load_agent
    agent = load_agent(run, which)
    rows = []
    for greedy in (True, False):
        agent.deterministic = greedy
        vh = match(agent, HeuristicAgent(7), games, seed=50_000)["win_rate"]
        vr = match(agent, RandomAgent(7), games, seed=60_000)["win_rate"]
        ci = 1.96 * math.sqrt(vh * (1 - vh) / games)
        rows.append([label, "greedy" if greedy else "stochastic", vh, ci, vr])
        print(f"  {label:<28} {'greedy' if greedy else 'stochastic':<10} "
              f"vs heuristic {vh:.3f} ± {ci:.3f} | vs random {vr:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20_000, help="heuristic games for imitation data")
    ap.add_argument("--bc-epochs", type=int, default=4)
    ap.add_argument("--bc-lr", type=float, default=1e-3)
    ap.add_argument("--ppo-steps", type=int, default=1_000_000)
    ap.add_argument("--ppo-lr", type=float, default=1e-4)
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("=== 1. recording heuristic games ===")
    data = generate(args.games, args.gamma, args.seed)
    print(f"  {len(data[2])} decisions recorded")

    print("\n=== 2. imitation learning ===")
    behaviour_clone(data, args.bc_epochs, args.bc_lr, args.seed, "runs/bc_heuristic")
    rows = evaluate_run("runs/bc_heuristic", args.eval_games, "after imitation")

    print("\n=== 3. reinforcement learning (PPO) ===")
    from training import train_ppo
    argv = ["--opponent", "league", "--reward", "potential", "--arch", "embed",
            "--init-run", "runs/bc_heuristic", "--run-name", "ppo_bc",
            "--steps", str(args.ppo_steps), "--lr", str(args.ppo_lr), "--ent-coef", "0.005",
            "--p-heuristic", "0.5", "--p-random", "0.1", "--seed", str(args.seed),
            "--eval-every", "50000", "--eval-games", "200"]
    train_ppo.train(train_ppo.parse_args(argv))

    print("\n=== 4. final evaluation ===")
    rows += evaluate_run("runs/ppo_bc", args.eval_games, "after imitation + RL", "best")
    with open("beat_heuristic.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "mode", "win_vs_heuristic", "ci95", "win_vs_random"])
        for r in rows:
            w.writerow([r[0], r[1]] + [round(x, 4) for x in r[2:]])
    print("saved beat_heuristic.csv")


if __name__ == "__main__":
    main()

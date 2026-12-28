"""
Train a DQN / Double DQN agent against a fixed opponent.

Examples:
    python -m training.train_dqn --opponent random --steps 50000            # quick check (~few min)
    python -m training.train_dqn --opponent heuristic --steps 300000
    python -m training.train_dqn --opponent mixed --reward shaped --seed 1
    python -m training.train_dqn --opponent mixed --reward potential --arch embed --steps 500000

Outputs (in runs/<run_name>/):
    log.csv      step, episodes, epsilon, loss, win rate vs random / heuristic
    model.pt     final network weights
    best.pt      weights with the best win rate vs heuristic
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

import numpy as np

from agents.baselines import HeuristicAgent, RandomAgent
from agents.dqn import DQNAgent
from env.hanamikoji import HanamikojiEnv, bootstrap_done
from eval.evaluate import match


class MixedOpponent:
    """Each opponent decision (not each game) is random or heuristic play, 50/50:
    more varied training data. Documented in the report (section 4.2)."""

    def __init__(self, seed=0):
        self.r, self.h = RandomAgent(seed), HeuristicAgent(seed + 1)
        self.rng = random.Random(seed)

    def act(self, game, player):
        return (self.r if self.rng.random() < 0.5 else self.h).act(game, player)


def make_opponent(name, seed, run=None, greedy=False):
    if run is not None:
        # a frozen trained agent as the opponent (used for the exploitability test)
        from eval.agents_io import load_agent
        agent = load_agent(run)
        if hasattr(agent, "deterministic"):
            agent.deterministic = greedy
        return agent
    return {"random": RandomAgent, "heuristic": HeuristicAgent, "mixed": MixedOpponent}[name](seed)


def linear_epsilon(step, start, end, decay_steps):
    frac = min(1.0, step / decay_steps)
    return start + frac * (end - start)


def evaluate_agent(agent, n_games, seed):
    agent.epsilon = 0.0
    vs_r = match(agent, RandomAgent(seed), n_games, seed=10_000 + seed)["win_rate"]
    vs_h = match(agent, HeuristicAgent(seed), n_games, seed=20_000 + seed)["win_rate"]
    return vs_r, vs_h


def train(args):
    run_name = args.run_name or f"dqn_{args.arch}_{args.opponent}_{args.reward}_s{args.seed}"
    out_dir = os.path.join("runs", run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as cf:
        json.dump({"algo": "dqn", **vars(args)}, cf, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    opponent = make_opponent(args.opponent, args.seed, args.opponent_run, args.opponent_greedy)
    env = HanamikojiEnv(opponent, reward_mode=args.reward,
                        seed=args.seed, gamma=args.gamma)
    agent = DQNAgent(lr=args.lr, gamma=args.gamma, hidden=args.hidden,
                     buffer_size=args.buffer, batch_size=args.batch,
                     double=not args.no_double, seed=args.seed, arch=args.arch)

    obs, info = env.reset()
    mask = info["action_mask"]
    episodes, losses, best = 0, [], -1.0
    t0 = time.time()
    with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "episodes", "epsilon", "loss", "win_vs_random", "win_vs_heuristic", "seconds"])
        for step in range(1, args.steps + 1):
            eps = linear_epsilon(step, args.eps_start, args.eps_end, args.eps_decay)
            action = agent.select_action(obs, mask, eps)
            next_obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            # bootstrap is cut only on a real game end (term), not on the MAX_ROUNDS safety cap (trunc)
            agent.buffer.add(obs, action, reward, next_obs, info["action_mask"], bootstrap_done(term, trunc))
            obs, mask = next_obs, info["action_mask"]
            if done:
                episodes += 1
                obs, info = env.reset()
                mask = info["action_mask"]

            if step >= args.learning_starts and step % args.train_freq == 0:
                losses.append(agent.update())
            if step % args.target_update == 0:
                agent.sync_target()

            if step % args.eval_every == 0 or step == args.steps:
                vs_r, vs_h = evaluate_agent(agent, args.eval_games, args.seed)
                loss = float(np.mean(losses[-500:])) if losses else float("nan")
                log.writerow([step, episodes, round(eps, 4), round(loss, 5), vs_r, vs_h,
                              round(time.time() - t0, 1)])
                f.flush()
                print(f"step {step:>7} | ep {episodes:>6} | eps {eps:.3f} | loss {loss:.4f} | "
                      f"vs random {vs_r:.3f} | vs heuristic {vs_h:.3f} | {time.time() - t0:.0f}s")
                if vs_h > best:
                    best = vs_h
                    agent.save(os.path.join(out_dir, "best.pt"))
    agent.save(os.path.join(out_dir, "model.pt"))
    print(f"done. best win rate vs heuristic: {best:.3f}. outputs in {out_dir}/")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="random", choices=["random", "heuristic", "mixed"])
    ap.add_argument("--reward", default="sparse", choices=["sparse", "shaped", "potential"])
    ap.add_argument("--arch", default="mlp", choices=["mlp", "embed"],
                    help="mlp = one output per action; embed = action-embedding network")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--buffer", type=int, default=100_000)
    ap.add_argument("--learning-starts", type=int, default=5_000)
    ap.add_argument("--train-freq", type=int, default=4)
    ap.add_argument("--target-update", type=int, default=2_000)
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--eps-decay", type=int, default=100_000)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--opponent-run", default=None,
                    help="train against a frozen trained agent from this run folder (overrides --opponent)")
    ap.add_argument("--opponent-greedy", action="store_true",
                    help="with --opponent-run: the frozen PPO opponent plays its most likely action")
    ap.add_argument("--no-double", action="store_true", help="plain DQN instead of Double DQN")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())

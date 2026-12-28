"""
Train a PPO actor-critic agent, optionally with self-play against a league of
its own past versions.

Examples:
    python -m training.train_ppo --steps 6000 --eval-every 3000 --eval-games 20     # smoke test
    python -m training.train_ppo --opponent heuristic --steps 300000
    python -m training.train_ppo --opponent league --reward potential --arch embed --steps 500000

--opponent league: each episode the opponent is drawn from
    p_random    random agent
    p_heuristic heuristic agent
    rest        a frozen snapshot of the learner from the league (past versions,
                newest snapshot added every --snapshot-every updates, at most --league-size kept)
This avoids over-fitting to one fixed opponent (seen with DQN vs heuristic).

Outputs (runs/<run_name>/): log.csv (same columns as DQN + entropy), model.pt, best.pt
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
from agents.ppo import PPOAgent
from env.hanamikoji import HanamikojiEnv
from eval.evaluate import match


class League:
    def __init__(self, max_size, p_random, p_heuristic, seed, fixed=None, p_fixed=0.0):
        self.rng = random.Random(seed)
        self.random_agent = RandomAgent(seed)
        self.heuristic = HeuristicAgent(seed + 1)
        self.snapshots = []
        self.max_size = max_size
        self.p_random, self.p_heuristic = p_random, p_heuristic
        # fixed opponents that always stay in the league (e.g. exploiters / best responses)
        self.fixed = list(fixed or [])
        self.p_fixed = p_fixed if self.fixed else 0.0

    def add(self, snapshot):
        self.snapshots.append(snapshot)
        if len(self.snapshots) > self.max_size:
            self.snapshots.pop(0)

    def sample(self):
        if self.fixed and self.rng.random() < self.p_fixed:
            return self.rng.choice(self.fixed)
        u = self.rng.random()
        if u < self.p_random or not self.snapshots:
            return self.random_agent if (u < self.p_random or self.rng.random() < 0.5) else self.heuristic
        if u < self.p_random + self.p_heuristic:
            return self.heuristic
        # newer snapshots are drawn a bit more often
        weights = [i + 1 for i in range(len(self.snapshots))]
        return self.rng.choices(self.snapshots, weights=weights)[0]


def evaluate_agent(agent, n_games, seed):
    vs_r = match(agent, RandomAgent(seed), n_games, seed=10_000 + seed)["win_rate"]
    vs_h = match(agent, HeuristicAgent(seed), n_games, seed=20_000 + seed)["win_rate"]
    return vs_r, vs_h


def train(args):
    run_name = args.run_name or f"ppo_{args.arch}_{args.opponent}_{args.reward}_s{args.seed}"
    out_dir = os.path.join("runs", run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as cf:
        json.dump({"algo": "ppo", **vars(args)}, cf, indent=2)
    random.seed(args.seed)
    np.random.seed(args.seed)

    agent = PPOAgent(arch=args.arch, hidden=args.hidden, lr=args.lr, gamma=args.gamma,
                     lam=args.lam, clip=args.clip, epochs=args.epochs, minibatch=args.minibatch,
                     ent_coef=args.ent_coef, seed=args.seed)
    if args.init_run:
        # continue training from an earlier run's weights (same --arch and --hidden)
        agent.load(os.path.join(args.init_run, "model.pt"))
        print(f"initialised from {args.init_run}/model.pt")
    league = None
    if args.opponent == "league":
        fixed = []
        for run in args.fixed_opponent:
            from eval.agents_io import load_agent
            fixed.append(load_agent(run, "model"))
        league = League(args.league_size, args.p_random, args.p_heuristic, args.seed,
                        fixed=fixed, p_fixed=args.p_fixed)
        opponent = league.sample()
    else:
        opponent = {"random": RandomAgent, "heuristic": HeuristicAgent}[args.opponent](args.seed)
    env = HanamikojiEnv(opponent, reward_mode=args.reward, seed=args.seed, gamma=args.gamma)

    obs, info = env.reset()
    mask = info["action_mask"]
    step, updates, episodes, best = 0, 0, 0, -1.0
    next_eval = args.eval_every
    t0 = time.time()
    with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "episodes", "entropy", "loss", "win_vs_random", "win_vs_heuristic",
                      "seconds"])
        while step < args.steps:
            buf = {"obs": [], "mask": [], "act": [], "logp": [], "val": [], "rew": [], "done": []}
            for _ in range(args.rollout):
                a, logp, v = agent.policy_step(obs, mask)
                next_obs, r, term, trunc, info = env.step(a)
                done = term or trunc
                # Unlike DQN, the rollout buffer has no next_obs: GAE bootstraps from the NEXT
                # entry's value, which after a reset belongs to a new game. So a truncated game
                # must also cut the bootstrap here (done=1). Truncation (MAX_ROUNDS safety cap)
                # never happened in our runs, so this choice does not affect any result.
                for k, x in zip(buf.keys(), (obs, mask, a, logp, v, r, float(done))):
                    buf[k].append(x)
                obs, mask = next_obs, info["action_mask"]
                step += 1
                if done:
                    episodes += 1
                    if league is not None:
                        env.opponent = league.sample()
                    obs, info = env.reset()
                    mask = info["action_mask"]
            buf["last_val"] = agent.policy_step(obs, mask)[2]
            stats = agent.update(buf)
            updates += 1
            if league is not None and updates % args.snapshot_every == 0:
                league.add(agent.snapshot())

            if step >= next_eval or step >= args.steps:
                next_eval += args.eval_every
                vs_r, vs_h = evaluate_agent(agent, args.eval_games, args.seed)
                log.writerow([step, episodes, round(stats["entropy"], 4),
                              round(stats["v_loss"], 5), vs_r, vs_h, round(time.time() - t0, 1)])
                f.flush()
                print(f"step {step:>7} | ep {episodes:>6} | entropy {stats['entropy']:.3f} | "
                      f"v_loss {stats['v_loss']:.4f} | vs random {vs_r:.3f} | "
                      f"vs heuristic {vs_h:.3f} | {time.time() - t0:.0f}s")
                if vs_h > best:
                    best = vs_h
                    agent.save(os.path.join(out_dir, "best.pt"))
    agent.save(os.path.join(out_dir, "model.pt"))
    print(f"done. best win rate vs heuristic: {best:.3f}. outputs in {out_dir}/")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="league", choices=["random", "heuristic", "league"])
    ap.add_argument("--reward", default="potential", choices=["sparse", "shaped", "potential"])
    ap.add_argument("--arch", default="embed", choices=["mlp", "embed"])
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--rollout", type=int, default=2048, help="agent steps per PPO update")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95, help="GAE lambda")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--league-size", type=int, default=10)
    ap.add_argument("--snapshot-every", type=int, default=5, help="updates between snapshots")
    ap.add_argument("--p-random", type=float, default=0.1)
    ap.add_argument("--p-heuristic", type=float, default=0.3)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--init-run", default=None, help="start from this run's model.pt")
    ap.add_argument("--fixed-opponent", action="append", default=[],
                    help="run folder of a frozen agent kept in the league (repeatable)")
    ap.add_argument("--p-fixed", type=float, default=0.4,
                    help="probability that an episode is played against a fixed opponent")
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())

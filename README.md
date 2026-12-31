# Hanamikoji RL

Reinforcement-learning agents for the two-player card game **Hanamikoji**.

## Install
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Included trained agents
`runs/` is not in git except the agents behind the main results (about 1 MB each), so the
evaluation, tournament, demo and exploitability test run without any training:
`bc_heuristic` (imitation only), `ppo_bc` (imitation + PPO 1M), `ppo_bc_long` (final, 2M),
`ppo_long` (PPO from scratch), `ppo_robust_2` (PPO with exploiters), `dqn_embed_mixed_potential_s0`,
and seeds 1–2 of the imitation + RL stage (`ppo_bc_s1`, `ppo_bc_s2`, `ppo_bc_long_s1`, `ppo_bc_long_s2`).
Every other run is recreated by the commands below. `ppo_long` and `dqn_embed_mixed_potential_s0` have no
`config.json`; `eval/agents_io.py` infers their algorithm and architecture from the folder name. Evaluations load `best.pt` (the checkpoint
with the best win rate on the 200-game training evaluations, seeds 20,000+); all reported final
comparisons (`eval/compare.py`, imitation evaluation, sweep) are then measured on seeds 50,000+. The
tournament and exploitability tests use lower seeds; none of them is used to select a model.

## Reproducing the report, in order
1. `python -m pytest -q` — engine checks.
2. `SEEDS="0 1 2" bash scripts/run_seeds.sh` — DQN ablation and PPO league, 3 seeds (section 4.2, 4.5).
   Without `SEEDS` the script runs only seeds 1 and 2.
   `python -m training.train_ppo --steps 1000000 --run-name ppo_long` — PPO from scratch, 1M steps, seed 0
   (4.3). This overwrites the included `runs/ppo_long`.
3. Robustness, in this order:
   `python -m eval.exploit --target runs/ppo_long --steps 200000 --out exploit_results_ppo_long.csv` (4.7), then
   `python -m training.robust_ppo --iters 2 --ppo-steps 300000 --br-steps 200000` (4.8), which reuses the
   exploiters trained by the first command.
4. `python -m training.beat_heuristic --games 20000 --ppo-steps 1000000` — imitation + RL (4.9).
5. `bash scripts/final_run.sh` — 2M-step agent, comparison, tournament, exploitability of `ppo_bc` (4.9–4.10).
6. `python -m training.sweep` — hyperparameter sweep (4.11).
7. `bash scripts/final_checks.sh` — seat advantage, imitation accuracy on held-out games,
   exploitability of the final agent `ppo_bc_long`.
8. `caffeinate -i bash scripts/seeds_bc.sh` — seeds 1 and 2 of the imitation + RL stage (4.9), ~2 h.

## Run
```bash
python -m pytest -q                                          # 15 tests (rules, clone, truncation)
python -m eval.evaluate --a random --b random --games 10000  # sanity: ~50%
python -m eval.evaluate --a heuristic --b random --games 2000

# DQN (Double DQN by default)
python -m training.train_dqn --steps 6000 --eval-every 3000 --eval-games 20   # smoke test
python -m training.train_dqn --opponent random --steps 100000
python -m training.train_dqn --opponent heuristic --steps 300000
python -m eval.plot runs/dqn_random_sparse_s0 runs/dqn_heuristic_sparse_s0

# PPO actor-critic with self-play league (defaults: --opponent league --reward potential --arch embed)
python -m training.train_ppo --steps 6000 --eval-every 3000 --eval-games 20   # smoke test
python -m training.train_ppo --steps 300000
python -m training.train_ppo --steps 1000000 --run-name ppo_long    # PPO from scratch, 1M steps (~40 min)

# Experiments for the report
bash scripts/run_seeds.sh                    # ablation + PPO, seeds 1 and 2 (~2 h)
python -m eval.summarize runs/*              # mean ± std over seeds -> summary.csv, summary_curves.png
python -m eval.tournament runs/*_s0 runs/ppo_long --games 200 --ppo-greedy   # round robin + Elo
python -m eval.exploit --target runs/ppo_long --steps 200000   # exploitability: stochastic vs greedy PPO

# Make PPO harder to exploit: exploiters in the league (~45 min)
python -m training.robust_ppo --iters 2 --ppo-steps 300000 --br-steps 200000

# Imitate the heuristic, then improve with PPO (AlphaGo recipe) (~45-60 min)
python -m training.beat_heuristic --games 20000 --ppo-steps 1000000

# Hyperparameter sweep of the PPO fine-tuning stage: 15 runs from runs/bc_heuristic (~1.5-2 h)
python -m training.sweep                     # -> sweep_results.csv, sweep_heatmap.png

# Final experiments (continue best agent to 2M steps, compare, tournament, exploitability)
bash scripts/final_run.sh 2>&1 | tee final_run.log

# Demo: play against an agent in the terminal
python -m scripts.play --opponent runs/ppo_bc_long --greedy   # final agent
```

## Structure
```
env/hanamikoji.py   game engine (HanamikojiGame) + single-agent wrapper (HanamikojiEnv)
agents/baselines.py RandomAgent, HeuristicAgent (1-ply greedy with minimax on responses)
agents/dqn.py       DQN / Double DQN with action masking + replay buffer (--arch mlp | embed)
agents/ppo.py       PPO actor-critic with action masking and GAE
training/train_ppo.py PPO training, optional self-play league of past snapshots
training/train_dqn.py training loop, periodic evaluation, logs to runs/<name>/log.csv
eval/evaluate.py    head-to-head matches with 95% CI
eval/plot.py        learning curves from log.csv files
eval/summarize.py   mean ± std across seeds, grouped learning curves
eval/tournament.py  round-robin between saved agents, Bradley-Terry Elo, heatmap
eval/agents_io.py   load a trained agent from a run folder
training/robust_ppo.py PPO with exploiters kept in its league + final exploitability
training/beat_heuristic.py imitation learning from the heuristic + PPO fine-tuning
training/sweep.py   hyperparameter sweep of the PPO fine-tuning stage
eval/compare.py     fair comparison of agents on the same seeded games
scripts/final_run.sh final experiments (2M-step agent, comparison, tournament, exploitability)
eval/exploit.py     exploitability test (train a best response against a frozen agent)
scripts/run_seeds.sh multi-seed experiment runner
scripts/seeds_bc.sh  seeds 1-2 of the imitation + RL stage, then a same-games comparison
eval/final_checks.py + scripts/final_checks.sh  seat advantage, held-out imitation accuracy, final exploitability
scripts/play.py     play against any agent in the terminal
tests/              rule tests
```

## Problem formulation (summary)
- **Observation** (91 floats, player's point of view, no hidden info): own hand, both
  sides, markers (one-hot), used tokens of both players, own secret / discards,
  pending offer (when responding), phase, round, deck size, opponent hand size.
- **Actions** (534 discrete, masked): 7 secret + 28 discard + 84 gift + 406 competition
  + 7 gift-responses + 2 competition-responses. Use `info["action_mask"]`.
- **Reward**: `sparse` (+1 / -1), `potential` (sparse + γΦ(s')−Φ(s), Φ = 0.5·heuristic eval/21;
  policy-invariant, Ng et al. 1999; used in the main experiments) or `shaped` (+ 0.1·(my charm − opp charm)/21 at each round end).
- **Hidden info**: removed card, opponent hand, opponent secret & discards, deck.
  `game.hidden_opponent_hand(p)` returns the true opponent hand (target for an
  opponent-modelling auxiliary head; never feed it as input).

## Main results
| agent | vs random | vs heuristic | final Elo |
|---|---|---|---|
| heuristic | 88.0% ± 1.4 | – | 1238 |
| imitation only | 79.2% | 35.5% ± 2.1 | – |
| imitation + PPO 1M (`runs/ppo_bc`) | 84.9% ± 1.6 | 66.7% ± 2.1 | 1295 |
| **imitation + PPO 2M (`runs/ppo_bc_long`)** | **85.4% ± 1.5** | **72.9% ± 1.9** | **1345** |

2,000 games per cell, same seeds for every agent (`eval/compare.py`). Over 3 seeds of the RL stage
(`bash scripts/seeds_bc.sh`, same imitation model): 64.9% ± 2.8 vs heuristic after 1M steps and
71.6% ± 2.8 after 2M (all three seeds 67.7–74.3%); vs random 83.8% ± 1.4 and 85.7% ± 0.5. Elo from the final
round-robin (7 agents, 400 games per pair). A fresh exploiter beats `runs/ppo_bc` in only
53–57% of games and the final `runs/ppo_bc_long` in 64–67% (vs 84–89% for PPO trained from scratch). Full results and ablations: report/.

## Baseline results (seed 0)
| match | win rate (A) | games |
|---|---|---|
| random vs random | 0.503 ± 0.010 | 10,000 |
| heuristic vs random | 0.870 ± 0.015 | 2,000 |
| heuristic vs heuristic | 0.496 ± 0.031 | 1,000 |

## Notes
- If you edit `game.state` by hand (tests, debugging), set `game._legal_key = None`.
- `MAX_ROUNDS = 10` is a safety cap (truncation); no game reached it in testing.
- `HanamikojiGame(three_round_rule=True)` enables the variant in some rulebook printings
  (after round 3 the player with more charm wins). Off by default; 2-7% of games go past round 3.

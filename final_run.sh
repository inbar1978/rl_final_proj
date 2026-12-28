#!/usr/bin/env bash
# Final experiments, run once from the project folder with the venv active:
#     bash scripts/final_run.sh 2>&1 | tee final_run.log
# Total ~60 minutes on a MacBook Air. Every step writes its results to files in this folder.
set -e

echo "=== 1/4  continue the best agent (imitation + RL) for 1M more PPO steps ==="
python -m training.train_ppo --init-run runs/ppo_bc --run-name ppo_bc_long \
  --opponent league --reward potential --arch embed --steps 1000000 \
  --lr 0.0001 --ent-coef 0.005 --p-heuristic 0.5 --p-random 0.1 --eval-every 50000

echo "=== 2/4  fair comparison on the same 2000 games ==="
python -m eval.compare runs/ppo_bc runs/ppo_bc_long --games 2000 | tee final_compare.txt

echo "=== 3/4  round-robin tournament with all main agents (400 games per pair) ==="
python -m eval.tournament runs/dqn_embed_mixed_potential_s0 runs/ppo_long runs/ppo_robust_2 \
  runs/ppo_bc runs/ppo_bc_long --games 400

echo "=== 4/4  exploitability of the imitation + RL agent ==="
python -m eval.exploit --target runs/ppo_bc --steps 200000

echo "=== done: final_compare.txt, tournament_elo.csv, tournament_heatmap.png, exploit_results.csv ==="

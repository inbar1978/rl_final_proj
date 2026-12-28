#!/usr/bin/env bash
# Repeat the imitation + RL stage with two more seeds (same imitation model, same settings
# as runs/ppo_bc and runs/ppo_bc_long), then compare all 3 seeds on the same 2,000 games.
# ~2 hours on a MacBook Air. Run from the project folder with the venv active:
#     caffeinate -i bash scripts/seeds_bc.sh 2>&1 | tee seeds_bc.log
set -e
COMMON="--opponent league --reward potential --arch embed --steps 1000000 --lr 0.0001
        --ent-coef 0.005 --p-heuristic 0.5 --p-random 0.1 --eval-every 50000 --eval-games 200"
for s in 1 2; do
  echo "=== seed $s: imitation + PPO, steps 0-1M ==="
  python -m training.train_ppo --init-run runs/bc_heuristic --run-name ppo_bc_s$s --seed $s $COMMON
  echo "=== seed $s: continued PPO, steps 1M-2M ==="
  python -m training.train_ppo --init-run runs/ppo_bc_s$s --run-name ppo_bc_long_s$s --seed $s $COMMON
done
echo "=== fair comparison of all 3 seeds on the same 2,000 games ==="
python -m eval.compare runs/ppo_bc runs/ppo_bc_s1 runs/ppo_bc_s2 \
  runs/ppo_bc_long runs/ppo_bc_long_s1 runs/ppo_bc_long_s2 --games 2000 | tee seeds_bc_compare.txt
echo "=== done: seeds_bc_compare.txt ==="

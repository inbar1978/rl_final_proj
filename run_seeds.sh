#!/usr/bin/env bash
# Run the main DQN ablation (arch x reward) and PPO for 3 seeds each.
# Usage (from the project folder, with the venv active):
#     bash scripts/run_seeds.sh            # all configs, seeds 1 2 (seed 0 already done)
#     SEEDS="0 1 2" bash scripts/run_seeds.sh
# Each DQN run takes ~11 min and each PPO run ~11 min on a MacBook Air.
set -e
SEEDS=${SEEDS:-"1 2"}
STEPS=${STEPS:-300000}

for s in $SEEDS; do
  for arch in mlp embed; do
    for reward in sparse potential; do
      python -m training.train_dqn --opponent mixed --arch $arch --reward $reward \
        --steps $STEPS --seed $s
    done
  done
  python -m training.train_ppo --steps $STEPS --seed $s
done

python -m eval.summarize runs/*

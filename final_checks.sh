#!/usr/bin/env bash
# Final review checks (~25 minutes on a laptop):
#   1+2. seat advantage + imitation accuracy on held-out games   (~5 min)
#   3.   exploitability of the FINAL agent runs/ppo_bc_long       (~20 min)
set -e
python -m eval.final_checks
python -m eval.exploit --target runs/ppo_bc_long --out exploit_results_final.csv
echo "=== done: final_checks.csv, exploit_results_final.csv ==="

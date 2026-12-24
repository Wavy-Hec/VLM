#!/bin/bash
# Check that a Go2 policy walks at the speed and heading it is told to:
#   sbatch jobs/verify_go2.sh
#   sbatch jobs/verify_go2.sh --camera follow --record
#SBATCH --job-name=verify_go2
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00

set -e
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python -m vlmrl.rl.verify_go2 \
    --path models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl \
    --n_steps 1000 \
    --eval_window 300 \
    "$@"

#!/bin/bash
# Train a robot to walk, the Go2 by default:
#   sbatch jobs/train.sh
#   sbatch jobs/train.sh --config-name g1_imitation
#SBATCH --job-name=train
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

set -e
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

# To upload the training curves: WANDB_MODE=online sbatch jobs/train.sh
export WANDB_MODE="${WANDB_MODE:-offline}"

python -m vlmrl.rl.train --config-name go2 "$@"

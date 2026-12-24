#!/bin/bash
# Step 1 of the gap test: take the 30 pictures and check that Qwen can see the gap in them:
#   bash jobs/see_gap.sh --vlm_bits 8
#SBATCH --job-name=see_gap
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

set -e
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python -m vlmrl.gap_test.see "$@"

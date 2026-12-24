#!/bin/bash
# Walk the G1 straight ahead in each scene, with or without Qwen watching:
#   sbatch --gres=gpu:1 jobs/evaluate_g1.sh
#   sbatch jobs/evaluate_g1.sh --vlm --n_steps 1000
#SBATCH --job-name=evaluate_g1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=6
#SBATCH --time=06:00:00

set -e
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python -m vlmrl.vlm.evaluate_g1 "$@"

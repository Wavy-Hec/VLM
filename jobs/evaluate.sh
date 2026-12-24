#!/bin/bash
# Let Qwen steer the Go2 to the target in each scene, all scenes by default:
#   sbatch jobs/evaluate.sh --predictor history --history_size 3
#   bash jobs/evaluate.sh --vlm_bits 8 --predictor search --scenarios chair_01,couch_03
#SBATCH --job-name=evaluate
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=6
#SBATCH --time=48:00:00

set -e
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python -m vlmrl.vlm.evaluate --n_steps 1000 --deterministic "$@"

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
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

# The simulator runs on the first GPU and Qwen on the second, so they don't share memory.
python -m vlmrl.vlm.evaluate_g1 \
    --agent_path vlmrl/rl/outputs/2026-04-29/17-49-51/PPOJax_saved.pkl \
    --output_dir "outputs/evaluate_g1_$SLURM_JOB_ID" \
    --vlm_device cuda:1 \
    "$@"

#!/bin/bash
# Let Qwen steer the Go2 to the target in each scene, all scenes by default:
#   sbatch jobs/evaluate.sh --predictor history --history_size 3
#   sbatch jobs/evaluate.sh --predictor search --scenarios chair_01,couch_03
#SBATCH --job-name=evaluate
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=6
#SBATCH --time=48:00:00

set -e
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

# The simulator runs on the first GPU and Qwen on the second, so they don't share memory.
python -m vlmrl.vlm.evaluate \
    --agent_path models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl \
    --output_dir "outputs/evaluate_$SLURM_JOB_ID" \
    --vlm_device cuda:1 \
    --n_steps 1000 \
    --deterministic \
    "$@"

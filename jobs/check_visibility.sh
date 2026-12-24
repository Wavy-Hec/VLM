#!/bin/bash
# Turn the robot on the spot and mark on each view whether the target is really visible:
#   sbatch jobs/check_visibility.sh --scenario kitchen_01
#SBATCH --job-name=check_visibility
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00

set -e
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

python -m vlmrl.vlm.check_visibility \
    --output_dir "outputs/check_visibility_$SLURM_JOB_ID" \
    "$@"

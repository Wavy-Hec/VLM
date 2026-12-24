#!/bin/bash
# Save a 4K picture of a scene:
#   sbatch jobs/render_scene.sh --scenario chair_01 --output outputs/chair_01.png
#SBATCH --job-name=render_scene
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00

set -e
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python -m vlmrl.render_scene --width 3840 --height 2160 "$@"

#!/bin/bash
### Pure AMP baseline for Unitree G1 — for comparison only, NOT active development.
### Documented in memory: G1 single-clip AMP fails (see project_g1_amp_stopped.md).
### Run this only when you need a fresh AMP video to compare against the
### imitation walker.
###
### Don't expect clean walking — prior runs of this exact baseline produced
### fidgety/frozen-arm gaits because the discriminator only sees forward-walk
### mocap and the task term commands turning. The output is meaningful as a
### baseline figure for the thesis ("here's what cold-init AMP gives us"),
### not as a working policy.

#SBATCH --job-name=g1-amp-baseline
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.train_g1_amp_baseline.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.train_g1_amp_baseline.err
#SBATCH -N 1
#SBATCH -p gpua30q
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

export WANDB_MODE=disabled

export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_compile_cache"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

# Trajectory cache is robot+goal-specific; if a prior G1+vel/heading run wrote
# expert_traj.npz it can be reused. If the cache is stale (from a different
# robot or goal), delete it manually before running.
echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

cd /home/hectorlugo02/VLM/vlmrl/rl

python train_amp.py \
    --config-path=/home/hectorlugo02/VLM/vlmrl/rl/env_configs \
    --config-name=g1_amp

echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

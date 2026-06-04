#!/bin/bash
### DeepMimic-style imitation training for Unitree G1.
### Trains a PPO policy with MimicReward against the G1 walk mocap clip
### (auto-downloaded by ImitationFactory from the LocoMuJoCo huggingface dataset).
### Expected output: a policy that walks naturally by tracking the mocap.

#SBATCH --job-name=locomujoco-g1-imitation
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.train_g1_imitation.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.train_g1_imitation.err
#SBATCH -N 1
#SBATCH -p gpua30q
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

export WANDB_MODE=disabled

# Persist JAX compile cache across runs to skip the first-time XLA fusion-autotuner pass.
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_compile_cache"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

cd /home/hectorlugo02/VLM/vlmrl/rl

python train.py \
    --config-path=/home/hectorlugo02/VLM/vlmrl/rl/env_configs \
    --config-name=g1_imitation

echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

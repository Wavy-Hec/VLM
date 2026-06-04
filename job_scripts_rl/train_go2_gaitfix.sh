#!/bin/bash
### Retrain Go2 velocity/heading policy with posture regularization to fix the
### leg-splay gait (nominal_joint_pos_coeff was 0.0 -> now 1.0 on the hip joints).

#SBATCH --job-name=go2-train-gaitfix
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.train_go2_gaitfix.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.train_go2_gaitfix.err
#SBATCH -N 1
#SBATCH -p gpua30q
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# Adapted to hectorlugo02's env (original train_go2.sh used borrowed
# miniconda3/loco-mujoco-env/chenyuanwang01 paths).
source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

export MUJOCO_GL=egl
export WANDB_MODE=offline   # not logged in; log locally, checkpoint still saved

# Run from the rl dir so hydra writes outputs to rl/outputs/<date>/<time>/.
cd /home/hectorlugo02/VLM/vlmrl/rl

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "reward fix: nominal_joint_pos_coeff=1.0 on [FL,FR,RL,RR]_hip_joint, symmetry_air_coeff=0.05"
echo "----------------------------------------"

PYTHONUNBUFFERED=1 python train.py \
    --config-path=/home/hectorlugo02/VLM/vlmrl/rl/env_configs \
    --config-name=go2

echo "  (train exit code: $?)"
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "newest checkpoint:"
ls -t /home/hectorlugo02/VLM/vlmrl/rl/outputs/*/*/PPOJax_saved.pkl 2>/dev/null | head -1

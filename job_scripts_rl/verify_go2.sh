#!/bin/bash
### Verify the frozen Go2 velocity/heading policy tracks scripted commands.
### Full-horizon run on GPU (fast, representative). Runs both candidate
### checkpoints so you can pick the actuator for the search env.

#SBATCH --job-name=go2-verify-tracking
#SBATCH --output=./.output_logs/%j.verify_go2.out
#SBATCH --error=./.output_logs/%j.verify_go2.err
#SBATCH -N 1
#SBATCH -p gpua30q
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# NOTE: adapted to hectorlugo02's environment. The original train_go2.sh used
# ~/miniconda3 + 'loco-mujoco-env' + chenyuanwang01 paths (borrowed/stale).
source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

REPO=/home/hectorlugo02/VLM
SCRIPT=$REPO/vlmrl/rl/verify_go2_tracking.py
CKPT_MARCH=$REPO/models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl
CKPT_APRIL=$REPO/vlmrl/rl/outputs/2026-04-29/17-49-51/PPOJax_saved.pkl

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

for CKPT in "$CKPT_MARCH" "$CKPT_APRIL"; do
    echo
    echo "========================================"
    echo "VERIFYING: $CKPT"
    echo "========================================"
    PYTHONUNBUFFERED=1 python "$SCRIPT" \
        --path "$CKPT" \
        --n_steps 1000 \
        --eval_window 300
    echo "  (script exit code: $?)"
done

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

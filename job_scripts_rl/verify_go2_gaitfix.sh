#!/bin/bash
### Re-verify the gait-fixed Go2 checkpoint: tracking PASS/FAIL + third-person
### video + per-step traces, in one job. Judges whether the leg-splay is gone.

#SBATCH --job-name=go2-verify-gaitfix
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.verify_gaitfix.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.verify_gaitfix.err
#SBATCH -N 1
#SBATCH -p gpua30q
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm
export MUJOCO_GL=egl

REPO=/home/hectorlugo02/VLM
CKPT=$REPO/vlmrl/rl/outputs/2026-06-03/11-38-47/PPOJax_saved.pkl   # coeff=2.0 pass

echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "checkpoint: $CKPT"
PYTHONUNBUFFERED=1 python "$REPO/vlmrl/rl/verify_go2_tracking.py" \
    --path "$CKPT" \
    --n_steps 600 \
    --eval_window 200 \
    --camera follow \
    --record \
    --csv "$REPO/outputs/go2_verify/traces_gaitfix.csv"
echo "  (exit $?)"
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

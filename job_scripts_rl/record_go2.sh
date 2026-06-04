#!/bin/bash
### Render a video of the frozen Go2 policy executing the command sweep
### (forward / turn-left / turn-right / go-then-stop) on flat ground.

#SBATCH --job-name=go2-record
#SBATCH --output=./.output_logs/%j.record_go2.out
#SBATCH --error=./.output_logs/%j.record_go2.err
#SBATCH -N 1
#SBATCH -p gpua30q
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm
export MUJOCO_GL=egl

REPO=/home/hectorlugo02/VLM
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
PYTHONUNBUFFERED=1 python "$REPO/vlmrl/rl/verify_go2_tracking.py" \
    --path "$REPO/models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl" \
    --n_steps 400 \
    --eval_window 150 \
    --camera follow \
    --record
echo "  (script exit code: $?)"
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

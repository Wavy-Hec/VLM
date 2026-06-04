#!/bin/bash
### Ground-truth visibility smoke test (task_spec.md §7).
### Spins the Go2 base through a 360 deg yaw sweep on an out-of-FOV scene and renders
### egocentric_cam + the GT verdict at each yaw, so you can eyeball that GT 'visible'
### matches the rendered frame and that the divider occludes the target where it should.
### No trained policy, no VLM — just MuJoCo model load + offscreen EGL render.

#SBATCH --job-name=gt-visibility
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.gt_visibility.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.gt_visibility.err
#SBATCH -N 1
#SBATCH -p gpul40q
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

# Headless OpenGL for offscreen rendering on a compute node.
export MUJOCO_GL=egl

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

# Validate on both purpose-built out-of-FOV search scenes.
SCENARIOS="kitchen_01 kitchen_02"
N_YAWS=36
OUTPUT_ROOT="/home/hectorlugo02/VLM/outputs/gt_validate_$(date +%Y%m%d_%H%M%S)"

for SCN in $SCENARIOS; do
    echo "=== Scenario: $SCN ==="
    python /home/hectorlugo02/VLM/vlmrl/vlm/validate_gt_visibility.py \
        --scenario "$SCN" \
        --robot go2 \
        --n_yaws "$N_YAWS" \
        --render_size 336 \
        --output_dir "$OUTPUT_ROOT/$SCN"
done

echo "----------------------------------------"
echo "Annotated frames + trace.jsonl under: $OUTPUT_ROOT"
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

conda deactivate

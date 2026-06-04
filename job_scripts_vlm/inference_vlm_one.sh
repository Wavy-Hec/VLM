#!/bin/bash
### One-scenario VLM+RL evaluation — generates a single MP4 to verify the pipeline.

#SBATCH --job-name=vlm-inference-one
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.vlm_one.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.vlm_one.err
#SBATCH -N 1
#SBATCH -p gpul40q
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=6

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

MODEL_PATH="/home/hectorlugo02/VLM/models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl"
VLM_FREQ=50
OUTPUT_DIR="/home/hectorlugo02/VLM/outputs/three_scenarios"
TEST_SCENARIOS="cardboard_box_01,chair_03,couch_03"

mkdir -p "$OUTPUT_DIR"

echo "Scenario        : $TEST_SCENARIOS"
echo "Agent           : $MODEL_PATH"
echo "VLM model       : Qwen/Qwen3-VL-8B-Instruct"
echo "Output dir      : $OUTPUT_DIR"
echo "Steps / episode : 1000"
echo "VLM every       : $VLM_FREQ steps"
echo "----------------------------------------"

python /home/hectorlugo02/VLM/vlmrl/vlm/eval_vlmrl_all_scenarios.py \
    --agent_path "$MODEL_PATH" \
    --vlm_device cuda:1 \
    --output_dir "$OUTPUT_DIR" \
    --n_steps 1000 \
    --vlm_update_freq $VLM_FREQ \
    --seed 0 \
    --scenarios "$TEST_SCENARIOS" \
    --deterministic

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

#!/bin/bash
### Go2 + HistoryVLMPredictor smoke test.
### Two-pass VLM with image history on Pass 1 (scene understanding) and
### Pass 3 (stop / bbox). Pass 2 (heading) stays current-frame-only.
###
### Motivation: in scenes where the target leaves the FOV briefly, a
### single-frame predictor effectively forgets. Conditioning Pass 1 / Pass 3
### on the last N frames lets the model remember which side the target was
### just on and how the robot has been approaching it.

#SBATCH --job-name=vlm-go2-history
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.vlm_go2_history.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.vlm_go2_history.err
#SBATCH -N 1
#SBATCH -p gpul40q
#SBATCH --gres=gpu:2
#SBATCH --time=999:00:00
#SBATCH --cpus-per-task=6

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

MODEL_PATH="/home/hectorlugo02/VLM/models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl"
VLM_FREQ=10
HISTORY_SIZE=3
OUTPUT_DIR="/home/hectorlugo02/VLM/outputs/history_$(date +%Y%m%d_%H%M%S)"
TEST_SCENARIOS="cardboard_box_01,chair_03,couch_03,kitchen_01"

mkdir -p "$OUTPUT_DIR"

echo "Scenario         : $TEST_SCENARIOS"
echo "Agent            : $MODEL_PATH"
echo "VLM model        : Qwen/Qwen3-VL-8B-Instruct"
echo "Predictor        : history (two-pass + history on Pass 1/Pass 3)"
echo "Output dir       : $OUTPUT_DIR"
echo "Steps / episode  : 1000"
echo "VLM every        : $VLM_FREQ steps"
echo "History size     : $HISTORY_SIZE past frames + current"
echo "----------------------------------------"

python /home/hectorlugo02/VLM/vlmrl/vlm/eval_vlmrl_all_scenarios.py \
    --agent_path "$MODEL_PATH" \
    --vlm_device cuda:1 \
    --output_dir "$OUTPUT_DIR" \
    --n_steps 1000 \
    --vlm_update_freq $VLM_FREQ \
    --seed 0 \
    --scenarios "$TEST_SCENARIOS" \
    --predictor history \
    --history_size $HISTORY_SIZE \
    --deterministic

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

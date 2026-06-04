#!/bin/bash
### Kitchen_01 + SearchStructuredVLMPredictor smoke test.
### Runs one scenario (kitchen_01) with the explicit, revisable structured-memory
### search (task_spec.md §4 — the contribution) to validate that the Go2 can find a
### target outside the initial FOV using a text belief store + invalidation-on-
### contradiction, instead of the frame-deque baseline (--predictor search).
###
### Ablation variants (swap the trailing flags):
###   --memoryless       -> blind-sweep baseline (store rendered empty)
###   --no_invalidation  -> revision disabled (accumulate-only belief)

#SBATCH --job-name=vlm-kitchen-structured
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.vlm_kitchen_structured.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.vlm_kitchen_structured.err
#SBATCH -N 1
#SBATCH -p gpul40q
#SBATCH --gres=gpu:2
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=6

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

MODEL_PATH="/home/hectorlugo02/VLM/models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl"
VLM_FREQ=10
OUTPUT_DIR="/home/hectorlugo02/VLM/outputs/kitchen_structured_$(date +%Y%m%d_%H%M%S)"
TEST_SCENARIOS="kitchen_01"

mkdir -p "$OUTPUT_DIR"

echo "Scenario         : $TEST_SCENARIOS"
echo "Agent            : $MODEL_PATH"
echo "VLM model        : Qwen/Qwen3-VL-8B-Instruct"
echo "Predictor        : search_structured (text belief store + invalidation-on-contradiction)"
echo "Output dir       : $OUTPUT_DIR"
echo "Steps / episode  : 800"
echo "VLM every        : $VLM_FREQ steps"
echo "Max search steps : 30"
echo "----------------------------------------"

python /home/hectorlugo02/VLM/vlmrl/vlm/eval_vlmrl_all_scenarios.py \
    --agent_path "$MODEL_PATH" \
    --vlm_device cuda:1 \
    --output_dir "$OUTPUT_DIR" \
    --n_steps 800 \
    --vlm_update_freq $VLM_FREQ \
    --seed 0 \
    --scenarios "$TEST_SCENARIOS" \
    --predictor search_structured \
    --max_search_steps 30 \
    --deterministic

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

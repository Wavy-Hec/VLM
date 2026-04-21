#!/bin/bash
### Sets the job's name.
#SBATCH --job-name=vlm-inference-all-one-pass

### Sets the job's output file and path.
#SBATCH --output=./.output_logs/%j.vlm_inference_all_one_pass.out

### Sets the job's error output file and path.
#SBATCH --error=./.output_logs/%j.vlm_inference_all_one_pass.err

### Requested number of nodes for this job.
#SBATCH -N 1

### Requested partition for the resource allocation.
#SBATCH -p sxmq

### Requested number of gpus
#SBATCH --gres=gpu:1

### Limit on the total run time of the job allocation.
### 24h: ~17 min/eval x 90 evals = ~25.5h worst case; many scenarios have no distractors.
#SBATCH --time=24:00:00

### Requested number of CPUs per task
#SBATCH --cpus-per-task=6

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

echo "Activating Jerry's Conda Python Venv"

### Using conda environment for Python 3.10
source ~/miniconda3/etc/profile.d/conda.sh
conda activate loco-mujoco-env

echo "----------------------------------------"

echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"

echo "----------------------------------------"

# Set model path - update <FILL_IN> to the checkpoint date/time subdirectory before submission
MODEL_PATH="/home/chenyuanwang01/VLM+RL/models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl"

VLM_FREQ=50  # Update VLM prediction every N steps

# Output directory for videos and results.json — update before submission
# OUTPUT_DIR="./final_evals_0404_sample_stop/eval_0404_Freq$VLM_FREQ\_Run5"
OUTPUT_DIR="./final_evals_0404_one_pass/eval_0404_Freq$VLM_FREQ\_Run10"

# OUTPUT_DIR="./testing_success_failure/"
# TEST_SCENARIOS="cardboard_box_01"

TEST_SCENARIOS="cardboard_box_01,chair_03,couch_03"

mkdir -p "$OUTPUT_DIR"

echo "Running batch VLM+RL navigation evaluation (hard scenarios only)"
echo "Scenarios: $TEST_SCENARIOS"
echo "Model: $MODEL_PATH"
echo "VLM Model: Qwen/Qwen3-VL-8B-Instruct"
echo "Output dir: $OUTPUT_DIR"
echo "Steps per evaluation: 1000"
echo "VLM update frequency: every 50 steps (20 VLM calls per evaluation)"

echo "----------------------------------------"
echo "Starting Batch VLM+RL Navigation Evaluation..."

python ~/VLM+RL/vlmrl/vlm/eval_vlmrl_all_scenarios.py \
    --agent_path "$MODEL_PATH" \
    --vlm_device cuda:0 \
    --output_dir "$OUTPUT_DIR" \
    --n_steps 1000 \
    --vlm_update_freq $VLM_FREQ \
    --seed 0 \
    --deterministic \

echo "Deactivating Jerry's Conda Python Venv"
conda deactivate

echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

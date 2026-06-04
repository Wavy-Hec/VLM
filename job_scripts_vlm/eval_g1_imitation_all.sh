#!/bin/bash
### v1 G1 imitation eval — full sweep over all 63 G1 scenarios (no VLM in v1).
### Run after eval_g1_imitation_one.sh confirms the loop works on a 3-scenario
### subset.

#SBATCH --job-name=g1-imitation-eval-all
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.g1_imit_all.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.g1_imit_all.err
#SBATCH -N 1
#SBATCH -p gpua30q
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

AGENT_PATH="/home/hectorlugo02/VLM/vlmrl/rl/outputs/2026-04-29/17-49-51/PPOJax_saved.pkl"
OUTPUT_DIR="/home/hectorlugo02/VLM/outputs/g1_imitation_all"

mkdir -p "$OUTPUT_DIR"

echo "Agent           : $AGENT_PATH"
echo "Scenarios       : all 63"
echo "Output dir      : $OUTPUT_DIR"
echo "Steps / episode : 500"
echo "Success dist    : 1.0 m"
echo "----------------------------------------"

python /home/hectorlugo02/VLM/vlmrl/vlm/eval_g1_imitation_scenarios.py \
    --agent_path "$AGENT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --n_steps 500 \
    --seed 0 \
    --success_distance 1.0

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

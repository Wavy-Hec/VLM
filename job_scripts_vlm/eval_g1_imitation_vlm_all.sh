#!/bin/bash
### v2 G1 imitation + VLM-in-the-loop eval — full sweep over all 62 scenarios.
### Run after eval_g1_imitation_vlm_one.sh confirms the loop on 3 scenarios.
### 5h walltime: ~5 min per scenario at vlm_freq=25 (≤20 VLM calls/episode at
### ~2s/call) + JAX setup overhead. Adjust freq if needed.

#SBATCH --job-name=g1-imit-vlm-all
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.g1_imit_vlm_all.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.g1_imit_vlm_all.err
#SBATCH -N 1
#SBATCH -p gpul40q
#SBATCH --gres=gpu:2
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=6

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

AGENT_PATH="/home/hectorlugo02/VLM/vlmrl/rl/outputs/2026-04-29/17-49-51/PPOJax_saved.pkl"
OUTPUT_DIR="/home/hectorlugo02/VLM/outputs/g1_imitation_vlm_all"

mkdir -p "$OUTPUT_DIR"

echo "Agent           : $AGENT_PATH"
echo "Scenarios       : all 62"
echo "Output dir      : $OUTPUT_DIR"
echo "Steps / episode : 500"
echo "VLM device      : cuda:1"
echo "VLM freq        : every 25 steps"
echo "----------------------------------------"

python /home/hectorlugo02/VLM/vlmrl/vlm/eval_g1_imitation_scenarios.py \
    --agent_path "$AGENT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --n_steps 1000 \
    --seed 0 \
    --vlm \
    --vlm_device cuda:1 \
    --vlm_freq 25 \
    --max_invisible_calls 4

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

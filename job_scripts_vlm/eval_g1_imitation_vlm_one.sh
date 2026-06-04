#!/bin/bash
### v2 G1 imitation + VLM-in-the-loop eval — 3 scenarios for smoke test.
### Mirrors the Go2 VLM+RL architecture: VLM observes egocentric frames every
### --vlm_freq steps and emits {visible, reached} booleans. SUCCESS on
### reached=true; LOST_TARGET on K consecutive invisible. Locomotion is the
### imitation forward walker.

#SBATCH --job-name=g1-imit-vlm-one
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.g1_imit_vlm_one.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.g1_imit_vlm_one.err
#SBATCH -N 1
#SBATCH -p gpul40q
#SBATCH --gres=gpu:2
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=6

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

AGENT_PATH="/home/hectorlugo02/VLM/vlmrl/rl/outputs/2026-04-29/17-49-51/PPOJax_saved.pkl"
OUTPUT_DIR="/home/hectorlugo02/VLM/outputs/g1_imitation_vlm_one"
TEST_SCENARIOS="chair_01,couch_03,bookshelf_02"

mkdir -p "$OUTPUT_DIR"

echo "Agent           : $AGENT_PATH"
echo "Scenarios       : $TEST_SCENARIOS"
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
    --scenarios "$TEST_SCENARIOS" \
    --vlm \
    --vlm_device cuda:1 \
    --vlm_freq 25 \
    --max_invisible_calls 4

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

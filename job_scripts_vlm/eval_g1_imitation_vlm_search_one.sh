#!/bin/bash
### v3 G1 imitation + VLM-driven search at episode start, then VLM in the
### loop during walk. Smoke test on 3 scenarios.
###
### Search phase (new): rotate the robot through 12 yaws (every 30°, full
### 360°), render each pose, ask the VLM "is the {target} visible?". First
### yaw where target is visible becomes the initial pose. If no yaw shows
### the target -> TARGET_NOT_FOUND, no walk.
###
### Walk phase (v2 unchanged): VLM observes every 25 steps, judges visible
### + reached. SUCCESS if reached=true; SUCCESS-DISTANCE if robot got close
### but VLM didn't catch it; FAILURE otherwise.
###
### The thesis story: VLM = perception (find/identify), RL = locomotion.

#SBATCH --job-name=g1-imit-vlm-search-one
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.g1_imit_vlm_search_one.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.g1_imit_vlm_search_one.err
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
OUTPUT_DIR="/home/hectorlugo02/VLM/outputs/g1_imitation_vlm_search_one"
TEST_SCENARIOS="chair_01,couch_03,bookshelf_02"

mkdir -p "$OUTPUT_DIR"

echo "Agent           : $AGENT_PATH"
echo "Scenarios       : $TEST_SCENARIOS"
echo "Output dir      : $OUTPUT_DIR"
echo "Steps / episode : 1000"
echo "VLM device      : cuda:1"
echo "VLM freq (walk) : every 25 steps"
echo "VLM search      : ENABLED (12 yaws, 30° steps)"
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
    --max_invisible_calls 4 \
    --vlm_search \
    --search_yaws "-180,-150,-120,-90,-60,-30,0,30,60,90,120,150"

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"

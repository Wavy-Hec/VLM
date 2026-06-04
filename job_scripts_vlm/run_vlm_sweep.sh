#!/bin/bash
###
### Parameterized Go2 + VLM evaluation launcher.
###
### Set env vars before sbatch (cleanest, handles commas in SCENARIOS):
###
###   # default: --predictor history --history_size 3 on 40 basic scenarios
###   sbatch /home/hectorlugo02/VLM/job_scripts_vlm/run_vlm_sweep.sh
###
###   # No-history baseline (paired comparison, same seed/scenarios)
###   PREDICTOR=twopass sbatch /home/hectorlugo02/VLM/job_scripts_vlm/run_vlm_sweep.sh
###
###   # History size ablation
###   PREDICTOR=history HISTORY_SIZE=2 sbatch /home/hectorlugo02/VLM/job_scripts_vlm/run_vlm_sweep.sh
###   PREDICTOR=history HISTORY_SIZE=4 sbatch /home/hectorlugo02/VLM/job_scripts_vlm/run_vlm_sweep.sh
###
###   # Single-pass + history
###   PREDICTOR=history_single sbatch /home/hectorlugo02/VLM/job_scripts_vlm/run_vlm_sweep.sh
###
###   # Subset of scenarios (commas OK because we set the var pre-sbatch)
###   SCENARIOS="chair_01,chair_02,couch_03" \
###       sbatch /home/hectorlugo02/VLM/job_scripts_vlm/run_vlm_sweep.sh
###
###   # Multiple knobs together
###   PREDICTOR=history HISTORY_SIZE=4 VLM_FREQ=25 SEED=1 \
###       sbatch /home/hectorlugo02/VLM/job_scripts_vlm/run_vlm_sweep.sh
###
### All env vars (with defaults):
###
###   PREDICTOR     huggingface | twopass | search | history | history_single
###                 (default: history)
###   HISTORY_SIZE  N past frames; ignored for huggingface/twopass
###                 (default: 3)
###   SCENARIOS     comma-separated scenario dirs
###                 (default: 40 basic scenarios — bookshelf/box/chair/couch x10)
###   VLM_FREQ      VLM call cadence in sim steps (default: 10)
###   N_STEPS       sim steps per scenario (default: 1000)
###   SEED          eval seed (default: 0)
###   DISCRETE      1 -> pass --discrete_heading (default: 0)
###   DIRECT_STOP   1 -> pass --direct_stop      (default: 0)
###   OUTPUT_DIR    full dir for results.json + mp4s
###                 (default: outputs/<predictor>_h<size>_<jobid>)
###   AGENT_PATH    Go2 PPO checkpoint
###                 (default: models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl)

#SBATCH --job-name=vlm-go2-sweep
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.vlm_go2_sweep.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.vlm_go2_sweep.err
#SBATCH -N 1
#SBATCH -p gpul40q
#SBATCH --gres=gpu:2
#SBATCH --time=999:00:00
#SBATCH --cpus-per-task=6
#SBATCH --export=ALL

# --- Defaults --------------------------------------------------------------
: "${PREDICTOR:=history}"
: "${HISTORY_SIZE:=3}"
: "${VLM_FREQ:=10}"
: "${N_STEPS:=1000}"
: "${SEED:=0}"
: "${DISCRETE:=0}"
: "${DIRECT_STOP:=0}"
: "${AGENT_PATH:=/home/hectorlugo02/VLM/models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl}"

# 40-scenario default sweep across basic single-object envs (10x each).
# Skips kitchen and other cluttered scenes — those need env work first.
DEFAULT_SCENARIOS=$(printf "%s," \
    bookshelf_{01..10} cardboard_box_{01..10} chair_{01..10} couch_{01..10})
DEFAULT_SCENARIOS="${DEFAULT_SCENARIOS%,}"
: "${SCENARIOS:=$DEFAULT_SCENARIOS}"

# Build a self-describing output dir if the caller didn't pin one.
: "${OUTPUT_DIR:=/home/hectorlugo02/VLM/outputs/${PREDICTOR}_h${HISTORY_SIZE}_${SLURM_JOB_ID:-local}}"

# --- Boilerplate -----------------------------------------------------------
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

mkdir -p "$OUTPUT_DIR"

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Predictor      : $PREDICTOR"
echo "History size   : $HISTORY_SIZE"
echo "VLM freq       : $VLM_FREQ steps"
echo "Steps / ep     : $N_STEPS"
echo "Seed           : $SEED"
echo "Discrete head  : $DISCRETE"
echo "Direct stop    : $DIRECT_STOP"
echo "Agent          : $AGENT_PATH"
echo "Output dir     : $OUTPUT_DIR"
echo "Scenarios      : $SCENARIOS"
echo "----------------------------------------"

# --- Build optional flag list ---------------------------------------------
EXTRA_FLAGS=()
if [[ "$DISCRETE" == "1" ]]; then
    EXTRA_FLAGS+=( --discrete_heading )
fi
if [[ "$DIRECT_STOP" == "1" ]]; then
    EXTRA_FLAGS+=( --direct_stop )
fi

python /home/hectorlugo02/VLM/vlmrl/vlm/eval_vlmrl_all_scenarios.py \
    --agent_path "$AGENT_PATH" \
    --vlm_device cuda:1 \
    --output_dir "$OUTPUT_DIR" \
    --n_steps "$N_STEPS" \
    --vlm_update_freq "$VLM_FREQ" \
    --seed "$SEED" \
    --scenarios "$SCENARIOS" \
    --predictor "$PREDICTOR" \
    --history_size "$HISTORY_SIZE" \
    --deterministic \
    "${EXTRA_FLAGS[@]}"

EXIT_CODE=$?

conda deactivate
echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')  (exit=$EXIT_CODE)"
exit $EXIT_CODE

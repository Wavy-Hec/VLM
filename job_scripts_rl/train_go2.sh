#!/bin/bash
### Sets the job's name.
#SBATCH --job-name=locomujoco-go2-train

### Sets the job's output file and path.
#SBATCH --output=./.output_logs/%j.train_go2.out

### Sets the job's error output file and path.
#SBATCH --error=./.output_logs/%j.train_go2.err

### Requested number of nodes for this job. Can be a single number or a range.
#SBATCH -N 1

### Requested partition (group of nodes, i.e. compute, bigmem, gpu, etc.) for the resource allocation.
#SBATCH -p gpua30q

### Requested number of gpus
#SBATCH --gres=gpu:1

### Limit on the total run time of the job allocation.
#SBATCH --time=12:00:00

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

echo "Activating Jerry's Conda Python Venv"

### Using conda environment for Python 3.10
source ~/miniconda3/etc/profile.d/conda.sh
conda activate loco-mujoco-env

echo "----------------------------------------"

echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"

echo "----------------------------------------"

echo "Running experiment.py"
python ~/VLM+RL/vlmrl/rl/train.py\
    --config-path=/home/chenyuanwang01/VLM+RL/vlmrl/rl/env_configs \
    --config-name=go2

echo "Deactivating Jerry's Conda Python Venv"
conda deactivate

echo "RUN DONE @ $(date '+%Y-%m-%d %H:%M:%S')"


#!/bin/bash
# Start of every job: go to the folder sbatch ran in (the repo root) and activate conda.

cd "$SLURM_SUBMIT_DIR" || exit 1
# shellcheck source=/dev/null
source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

export MUJOCO_GL=egl  # render without a screen
export XLA_FLAGS=--xla_gpu_triton_gemm_any=True  # faster matrix products on NVIDIA GPUs
export PYTHONUNBUFFERED=1  # write to the log right away
set -x  # print the full command in the .err log

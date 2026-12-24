#!/bin/bash
# One-time setup on your own computer, which needs an NVIDIA GPU and Linux, or Ubuntu inside Windows:
#   bash setup.sh
set -e
cd "$(dirname "$0")"

sudo apt-get install -y curl ffmpeg git libosmesa6  # ffmpeg saves videos, OSMesa draws pictures
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.10
# shellcheck source=/dev/null
source .venv/bin/activate
# The same versions as on the cluster.
grep -oE "[A-Za-z0-9_.-]+==\S+" environment.yml > .venv/versions.txt
uv pip install -r requirements.txt --constraints .venv/versions.txt

pytest
python - <<'PY'
import torch

if torch.cuda.is_available():
    print("Ready to run on", torch.cuda.get_device_name())
else:
    print("Installed, but no GPU was found. Check the driver with: nvidia-smi")
PY

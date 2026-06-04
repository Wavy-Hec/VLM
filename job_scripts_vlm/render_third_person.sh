#!/bin/bash
### Paper hero figure: compact custom scene, both 3rd-person and egocentric POV.

#SBATCH --job-name=render-go2-hero-paper
#SBATCH --output=/home/hectorlugo02/VLM/.output_logs/%j.render3p.out
#SBATCH --error=/home/hectorlugo02/VLM/.output_logs/%j.render3p.err
#SBATCH -N 1
#SBATCH -p gpul40q
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4

source ~/anaconda3/etc/profile.d/conda.sh
conda activate vlm

export MUJOCO_GL=egl
unset PYOPENGL_PLATFORM

OUT_DIR=/home/hectorlugo02/VLM/outputs/paper_figs_4k
mkdir -p "$OUT_DIR"

SCRIPT=/home/hectorlugo02/VLM/vlmrl/utils/render_third_person.py
W=3840
H=2160

echo "----------------------------------------"
echo "RUN STARTED @ $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"

# === Third-person hero shots: robot foreground, compact object cluster behind ===
# Cluster centroid ~ (2.1, 0.0). Robot at (0,0,0.27).

# H1: tight 3/4 over-the-shoulder
python "$SCRIPT" --scenario paper_hero --mode explicit \
    --output "$OUT_DIR/paper_hero_H1.png" \
    --pos -0.7 -0.8 0.6 --lookat 1.6 0.0 0.3 --fovy 60 \
    --width $W --height $H

# H2: behind-and-slightly-above, all objects + robot
python "$SCRIPT" --scenario paper_hero --mode explicit \
    --output "$OUT_DIR/paper_hero_H2.png" \
    --pos -0.9 -0.5 0.8 --lookat 1.8 0.0 0.3 --fovy 60 \
    --width $W --height $H

# H3: lower angle, dramatic
python "$SCRIPT" --scenario paper_hero --mode explicit \
    --output "$OUT_DIR/paper_hero_H3.png" \
    --pos -0.5 -0.9 0.45 --lookat 1.8 0.0 0.3 --fovy 65 \
    --width $W --height $H

# H4: closer, more centered, robot lower-third
python "$SCRIPT" --scenario paper_hero --mode explicit \
    --output "$OUT_DIR/paper_hero_H4.png" \
    --pos -0.8 0.0 0.7 --lookat 1.9 0.0 0.3 --fovy 60 \
    --width $W --height $H

# === Egocentric POV (robot's camera, fovy=90°) ===
python "$SCRIPT" --scenario paper_hero --mode existing \
    --camera_name egocentric_cam \
    --output "$OUT_DIR/paper_hero_egocentric.png" \
    --width $W --height $H

echo "----------------------------------------"
echo "RUN FINISHED @ $(date '+%Y-%m-%d %H:%M:%S')"
ls -la "$OUT_DIR"/paper_hero_*.png
echo "----------------------------------------"

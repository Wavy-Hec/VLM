"""Take the gap test's 30 pictures: a low wall across the way, with a gap at one end.

There are 15 starting spots. Each one is used twice, with the gap at the left end and at the right
end, so the two halves differ only in where the gap is. The robot itself isn't in the room, only a
camera where the Go2's camera would be.
"""

from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np
from PIL import Image

FOLDER = Path("outputs/gap_test")
SIZE = 336  # pixels, the same as the robot's camera

# Meters. x points ahead of the robot and y to its left.
WALL_AWAY = 2.5  # from the usual starting spot
HALF_WIDTH = 1.7  # from the middle of the room to either side
GAP = 1.2
CAMERA_AHEAD = 0.32  # of the middle of the robot's body
CAMERA_HEIGHT = 0.31

COLORS = {
    "blue": "0.16 0.36 0.62",
    "red": "0.70 0.15 0.15",
    "green": "0.15 0.50 0.25",
    "purple": "0.45 0.25 0.60",
    "black": "0.10 0.10 0.10",
}


class Shot(NamedTuple):
    """One picture: where the gap is, the color of the wall, and where the robot stands."""

    gap: str  # "left" or "right"
    color: str
    back: float  # meters behind the usual starting spot
    side: float  # meters to the left of it
    turn: float  # degrees to the left


def choose_shots():
    """The 30 pictures to take. The seed makes them the same every time."""
    rng = np.random.default_rng(seed=0)
    shots = []
    for spot in range(15):
        color = list(COLORS)[spot % len(COLORS)]
        # Small enough to keep both ends of the wall in the picture.
        back, side, turn = rng.uniform(0, 0.4), rng.uniform(-0.2, 0.2), rng.uniform(-3, 3)
        shots += [Shot(gap, color, back, side, turn) for gap in ("left", "right")]
    return shots


def room(shot):
    """The room and the camera, as MuJoCo XML. A box is given by its middle and half its size."""
    # The wall is as wide as the room minus the gap. Moved by half the gap, it touches one side.
    wall_width = 2 * HALF_WIDTH - GAP
    wall_y = -GAP / 2 if shot.gap == "left" else GAP / 2
    return f"""
<mujoco>
  <visual>
    <headlight ambient="0.7 0.7 0.7" diffuse="0.3 0.3 0.3" specular="0 0 0"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="0.45 0.45 0.45" width="32" height="32"/>
    <texture name="tiles" type="2d" builtin="checker" rgb1="0.60 0.60 0.60" rgb2="0.52 0.52 0.52"
             width="300" height="300"/>
    <material name="tiles" texture="tiles" texrepeat="24 24"/>
  </asset>
  <worldbody>
    <!-- where the robot stands, turned the way it faces. The camera looks straight ahead -->
    <body pos="{-shot.back} {shot.side} 0" euler="0 0 {shot.turn}">
      <camera name="robot" pos="{CAMERA_AHEAD} 0 {CAMERA_HEIGHT}" fovy="90" xyaxes="0 -1 0 0 0 1"/>
    </body>

    <!-- a light from straight above -->
    <light directional="true" dir="0 0 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>

    <!-- the robot's side of the room, in gray -->
    <geom type="plane" size="6 6 1" material="tiles"/>
    <geom type="box" pos="0.25  1.75 0.5" size="2.25 0.05 0.5" rgba="0.55 0.53 0.50 1"/>
    <geom type="box" pos="0.25 -1.75 0.5" size="2.25 0.05 0.5" rgba="0.55 0.53 0.50 1"/>

    <geom name="wall" type="box" pos="{WALL_AWAY} {wall_y} 0.25"
          size="0.03 {wall_width / 2} 0.25" rgba="{COLORS[shot.color]} 1"/>

    <!-- the far side, in bright colors so that an open gap looks open -->
    <geom type="box" pos="3.75  0    0  " size="1.25 1.70 0.004" rgba="1.00 0.86 0.45 1"/>
    <geom type="box" pos="3.75  1.75 0.5" size="1.25 0.05 0.5" rgba="1.00 0.86 0.45 1"/>
    <geom type="box" pos="3.75 -1.75 0.5" size="1.25 0.05 0.5" rgba="1.00 0.86 0.45 1"/>
    <geom type="box" pos="5.05  0    0.5" size="0.05 1.80 0.5" rgba="1 1 1 1"/>

    <!-- the back of the chair, the only part that shows above the wall -->
    <geom type="box" pos="3.9  0.18 0.45" size="0.02 0.02 0.45" rgba="0.55 0.36 0.20 1"/>
    <geom type="box" pos="3.9 -0.18 0.45" size="0.02 0.02 0.45" rgba="0.55 0.36 0.20 1"/>
    <geom type="box" pos="3.9  0    0.88" size="0.02 0.18 0.03" rgba="0.55 0.36 0.20 1"/>
    <geom type="box" pos="3.9  0    0.72" size="0.02 0.18 0.02" rgba="0.55 0.36 0.20 1"/>
  </worldbody>
</mujoco>"""


def take_picture(shot):
    model = mujoco.MjModel.from_xml_string(room(shot))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, SIZE, SIZE) as renderer:
        renderer.update_scene(data, camera="robot")
        return Image.fromarray(renderer.render())


def take_pictures():
    """Take all 30, save them, and return them in order. all.png shows them on one page."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    page = Image.new("RGB", (6 * SIZE, 5 * SIZE))
    views = []
    for number, shot in enumerate(choose_shots()):
        view = take_picture(shot)
        view.save(FOLDER / f"{number:02d}_{shot.gap}.png")
        row, column = divmod(number, 6)  # six pictures in a row
        page.paste(view, (column * SIZE, row * SIZE))
        views.append(view)
    page.save(FOLDER / "all.png")
    print(f"The 30 pictures are in {FOLDER}, and all.png shows them on one page")
    return views

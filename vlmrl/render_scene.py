"""Save a high-resolution picture of the Go2 in a scene.

    python -m vlmrl.render_scene --scenario chair_01 --output chair_01.png --pos -2 -3 2

The camera stands at --pos and looks at --lookat. --mode has two other kinds of camera.
"""

import argparse
import os

import cv2
import mujoco
import numpy as np

from vlmrl.scenes import robot_in_scene

OVERSIZE = 2  # drawn this many times larger, then shrunk to smooth the edges
ADDED_CAMERA = "picture"
# One light that casts shadows, and a weaker one from the other side.
LIGHTS = """
    <light directional="true" pos="3 -3 6" dir="-0.4 0.4 -1" castshadow="true"
           diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/>
    <light directional="true" pos="-3 3 5" dir="0.3 -0.3 -1" castshadow="false"
           diffuse="0.25 0.25 0.25" specular="0 0 0"/>"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Save a high-resolution picture of the Go2 in a scene.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("--scenario", required=True, help="name of the scene, such as chair_01")
    add("--output", required=True, help="picture to write (.png)")
    add("--width", type=int, default=1920, help="pixels")
    add("--height", type=int, default=1080, help="pixels")
    add(
        "--mode",
        default="explicit",
        choices=["explicit", "free", "existing"],
        help="a camera at --pos that looks at --lookat, MuJoCo's free camera, or one in the XML",
    )
    add("--pos", nargs=3, type=float, default=[-2.5, -3.0, 2.0], help="explicit: x y z in meters")
    add("--fovy", type=float, default=55.0, help="explicit: vertical field of view in degrees")
    add("--lookat", nargs=3, type=float, default=[2.0, 0.0, 0.5], help="explicit and free: x y z")
    add("--azimuth", type=float, default=140.0, help="free: degrees")
    add("--elevation", type=float, default=22.0, help="free: degrees")
    add("--distance", type=float, default=6.0, help="free: meters from --lookat")
    add("--camera_name", help="existing: name of the camera, such as egocentric_cam")
    args = parser.parse_args()
    if args.mode == "existing" and args.camera_name is None:
        parser.error("--mode existing needs --camera_name")
    return args


def spaced(numbers):
    return " ".join(f"{number:.6f}" for number in numbers)


def add_camera(robot_file, pos, lookat, fovy):
    """Write a camera at `pos` that looks at `lookat` into the robot's XML, with two lights."""
    forward = np.subtract(lookat, pos)
    right = np.cross(forward, [0, 0, 1])
    up = np.cross(right, forward)
    axes = [*(right / np.linalg.norm(right)), *(up / np.linalg.norm(up))]
    view = f'pos="{spaced(pos)}" xyaxes="{spaced(axes)}" fovy="{fovy}"'
    added = f'<worldbody>\n    <camera name="{ADDED_CAMERA}" {view}/>{LIGHTS}'
    robot_file.write_text(robot_file.read_text().replace("<worldbody>", added, 1))


def free_camera(args):
    camera = mujoco.MjvCamera()
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation
    camera.distance = args.distance
    camera.lookat[:] = args.lookat
    return camera


def render(model, data, camera, width, height):
    """Draw larger than asked, with finer shadows and smoother curves, then shrink."""
    wide, high = OVERSIZE * width, OVERSIZE * height
    model.vis.global_.offwidth, model.vis.global_.offheight = wide, high
    quality = model.vis.quality
    quality.shadowsize = max(quality.shadowsize, 8192)
    quality.offsamples = max(quality.offsamples, 8)
    quality.numslices = max(quality.numslices, 40)
    quality.numstacks = max(quality.numstacks, 20)
    with mujoco.Renderer(model, height=high, width=wide) as renderer:
        renderer.update_scene(data, camera)
        picture = renderer.render()
    return cv2.resize(picture, (width, height), interpolation=cv2.INTER_LANCZOS4)


def main():
    args = parse_args()
    with robot_in_scene("go2", args.scenario, os.getpid()) as robot_file:
        if args.mode == "explicit":
            add_camera(robot_file, args.pos, args.lookat, args.fovy)
        model = mujoco.MjModel.from_xml_path(str(robot_file))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)  # standing on bent legs
    mujoco.mj_forward(model, data)

    if args.mode == "explicit":
        camera = ADDED_CAMERA
    elif args.mode == "free":
        camera = free_camera(args)
    else:
        camera = args.camera_name
    picture = render(model, data, camera, args.width, args.height)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    cv2.imwrite(args.output, cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

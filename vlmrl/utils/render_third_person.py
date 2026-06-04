#!/usr/bin/env python3
"""
Render high-resolution third-person screenshots of the Go2 quadruped
inside a chosen scenario. Intended for paper figures: shows both the
robot and the surrounding objects from a configurable viewpoint.

Two camera modes:
  --mode free   : MjvCamera FREE camera (azimuth/elevation/distance/lookat)
  --mode explicit: injects a fixed-world <camera> tag with explicit pos
                   and lookat-derived xyaxes. Avoids MjvCamera convention
                   confusion.

Usage:
    python vlmrl/utils/render_third_person.py \
        --scenario bookshelf_08 \
        --output outputs/paper_figs/bookshelf_08.png \
        --mode explicit --pos -2 -3 2 --lookat 2 0 0.5
"""
import argparse
import os
import re
import sys

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import numpy as np
import cv2
import mujoco

_VLMRL_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _VLMRL_ROOT not in sys.path:
    sys.path.insert(0, _VLMRL_ROOT)

from utils.update_scenario import create_scenario_xml_copy, remove_scenario_xml_copy


DEFAULT_GO2_XML = os.path.abspath(os.path.join(
    os.path.dirname(__file__),
    # repo root is two levels up now (vlmrl/utils -> vlmrl -> VLM) after flattening
    "..", "..", "loco-mujoco", "loco-mujoco",
    "loco_mujoco", "models", "unitree_go2", "go2.xml",
))

CAM_NAME = "third_person_render"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--go2_xml", default=DEFAULT_GO2_XML)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--mode", choices=["free", "explicit", "existing"], default="explicit",
                   help="free=MjvCamera free, explicit=inject new fixed camera, "
                        "existing=use an already-defined named camera (e.g. egocentric_cam)")
    p.add_argument("--camera_name", default=None,
                   help="When --mode existing, name of the camera in the XML.")
    # Free-camera params
    p.add_argument("--azimuth", type=float, default=140.0)
    p.add_argument("--elevation", type=float, default=22.0)
    p.add_argument("--distance", type=float, default=6.0)
    # Explicit camera params
    p.add_argument("--pos", nargs=3, type=float, default=[-2.5, -3.0, 2.0],
                   help="Explicit camera position (world x y z).")
    p.add_argument("--lookat", nargs=3, type=float, default=[2.0, 0.0, 0.5])
    p.add_argument("--fovy", type=float, default=55.0)
    return p.parse_args()


def _compute_xyaxes(pos, lookat):
    """Build MuJoCo <camera xyaxes> tuple so the camera at `pos` looks at `lookat`.

    MuJoCo camera convention: camera looks down its -Z axis. xyaxes specifies the
    camera frame's X and Y axes (3 values each) expressed in the parent body frame.
    """
    pos = np.asarray(pos, dtype=float)
    lookat = np.asarray(lookat, dtype=float)
    forward = lookat - pos                    # camera -Z direction
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)       # camera +X
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)             # camera +Y
    up /= np.linalg.norm(up)
    return (*right, *up)


def _inject_camera_tag(xml_path, cam_name, pos, xyaxes, fovy, add_shadow_light=True):
    """Add a fixed-world <camera> element to the <worldbody> of xml_path.

    If add_shadow_light=True, also adds a directional light with castshadow=true
    so the rendered figure has crisp shadows under the robot and objects.
    """
    with open(xml_path, "r", encoding="utf-8") as f:
        content = f.read()
    cam_tag = (
        f'<camera name="{cam_name}" mode="fixed" '
        f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
        f'xyaxes="{" ".join(f"{v:.6f}" for v in xyaxes)}" '
        f'fovy="{fovy}" />'
    )
    inject = "\n    " + cam_tag
    if add_shadow_light:
        # Soft directional key light from above-front-right, plus a fill light.
        inject += (
            '\n    <light name="render_key" directional="true" '
            'pos="3 -3 6" dir="-0.4 0.4 -1" diffuse="0.6 0.6 0.6" '
            'specular="0.1 0.1 0.1" castshadow="true"/>'
            '\n    <light name="render_fill" directional="true" '
            'pos="-3 3 5" dir="0.3 -0.3 -1" diffuse="0.25 0.25 0.25" '
            'specular="0 0 0" castshadow="false"/>'
        )
    new_content, n = re.subn(
        r'(<worldbody>)', r'\1' + inject, content, count=1
    )
    if n == 0:
        raise RuntimeError(f"No <worldbody> found in {xml_path}")
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write(new_content)


def configure_free_camera(args):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = args.azimuth
    cam.elevation = args.elevation
    cam.distance = args.distance
    cam.lookat[:] = args.lookat
    return cam


def render(model, data, camera, width, height, ssaa=2):
    """Render at width*ssaa x height*ssaa, then downsample for clean anti-aliasing."""
    rw, rh = width * ssaa, height * ssaa
    if model.vis.global_.offheight < rh:
        model.vis.global_.offheight = rh
    if model.vis.global_.offwidth < rw:
        model.vis.global_.offwidth = rw
    # Crank quality settings: shadow map, MSAA offsamples, mesh tessellation.
    model.vis.quality.shadowsize = max(8192, int(model.vis.quality.shadowsize))
    model.vis.quality.offsamples = max(8, int(model.vis.quality.offsamples))
    model.vis.quality.numslices = max(40, int(model.vis.quality.numslices))
    model.vis.quality.numstacks = max(20, int(model.vis.quality.numstacks))

    renderer = mujoco.Renderer(model, height=rh, width=rw)
    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = True
    renderer.update_scene(data, camera=camera, scene_option=scene_option)
    frame = renderer.render()
    renderer.close()

    if ssaa > 1:
        # High-quality downsample (Lanczos) for SSAA-style anti-aliasing.
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LANCZOS4)
    return frame


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    suffix = f"render_{args.scenario}"
    xml_copy = create_scenario_xml_copy(args.go2_xml, args.scenario, suffix)
    try:
        if args.mode == "explicit":
            xyaxes = _compute_xyaxes(args.pos, args.lookat)
            _inject_camera_tag(xml_copy, CAM_NAME, args.pos, xyaxes, args.fovy)

        model = mujoco.MjModel.from_xml_path(xml_copy)
        data = mujoco.MjData(model)
        # Load the "home" keyframe so the Go2 stands in its natural pose
        # (legs bent at hip/knee) instead of fully extended.
        home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if home_id >= 0:
            mujoco.mj_resetDataKeyframe(model, data, home_id)
        mujoco.mj_forward(model, data)

        if args.mode == "explicit":
            camera = CAM_NAME
        elif args.mode == "existing":
            if not args.camera_name:
                raise ValueError("--mode existing requires --camera_name")
            camera = args.camera_name
        else:
            camera = configure_free_camera(args)
        frame_rgb = render(model, data, camera, args.width, args.height)

        cv2.imwrite(args.output, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        print(f"Saved: {args.output}  ({args.width}x{args.height})")
    finally:
        remove_scenario_xml_copy(xml_copy)


if __name__ == "__main__":
    main()

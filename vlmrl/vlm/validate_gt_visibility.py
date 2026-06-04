#!/usr/bin/env python3
"""
Standalone validation harness for the ground-truth visibility check (task_spec.md §7).

Loads a composed scenario model (robot + scene + target), spins the robot base through
a full yaw sweep at its spawn pose, and at each yaw:
  - renders the egocentric_cam frame (same camera + 336x336 the VLM is shown),
  - computes target_visible_gt (frustum + occlusion ray),
  - overlays the verdict and the projected target pixel,
  - saves an annotated PNG.

No trained policy, no VLM, no policy stepping — just MuJoCo model load + offscreen
render. The point is to *eyeball* that GT 'visible' agrees with the rendered frame (and
that the divider occludes the target where it should) before trusting GT for metrics.
Needs an OpenGL context (set MUJOCO_GL=egl on a headless cluster node).

Example:
    MUJOCO_GL=egl python validate_gt_visibility.py \
        --scenario kitchen_01 --output_dir /path/to/out --n_yaws 36
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import mujoco
import loco_mujoco  # noqa: F401  (used to locate the models tree + pull gt_visibility)

# vlmrl/vlm/ -> add vlmrl/ so we can import the (light) XML-copy utility.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.update_scenario import create_scenario_xml_copy, remove_scenario_xml_copy  # noqa: E402
from loco_mujoco.algorithms.gt_visibility import (  # noqa: E402
    resolve_cam_id, target_visible_gt, project_to_pixel, subtree_geom_ids, target_point,
)

# Resolve the real models tree via the imported package (robust to editable installs).
_MODELS_ROOT = os.path.join(os.path.dirname(os.path.realpath(loco_mujoco.__file__)), "models")
_ROBOT_TO_MODEL = {"go2": ("unitree_go2", "go2.xml"), "g1": ("unitree_g1", "g1.xml")}


def _robot_xml_path(robot):
    model_dir, xml_name = _ROBOT_TO_MODEL[robot]
    return os.path.join(_MODELS_ROOT, model_dir, xml_name)


def _scenarios_dir(robot):
    model_dir, _ = _ROBOT_TO_MODEL[robot]
    return os.path.join(_MODELS_ROOT, model_dir, "scenarios")


def _parse_scenario_md(scenario_dir):
    """Extract target/difficulty fields from scenario.md (same fields the eval reads)."""
    with open(os.path.join(scenario_dir, "scenario.md"), encoding="utf-8") as f:
        content = f.read()

    def grab(label, default="unknown"):
        m = re.search(rf"- {label}:\s*`([^`]+)`", content)
        return m.group(1) if m else default

    return {"target_type": grab("Target type"),
            "target_body_name": grab("Target body name"),
            "difficulty": grab("Difficulty"),
            "distance": grab("Distance bucket")}


def _target_body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def _yaw_quat(yaw):
    """Base free-joint quaternion [w, x, y, z] for a rotation `yaw` about +z."""
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])


def _base_qpos(model):
    """The scenario's intended spawn config: first keyframe if present, else qpos0."""
    if model.nkey > 0:
        return np.array(model.key_qpos[0], dtype=float)
    return np.array(model.qpos0, dtype=float)


def _annotate(img, gt, uv, yaw, render_wh):
    """Return a PIL image with the verdict and projected target pixel drawn on it."""
    from PIL import Image, ImageDraw
    W, H = render_wh
    im = Image.fromarray(np.ascontiguousarray(img)).convert("RGB")
    d = ImageDraw.Draw(im)
    color = (0, 220, 0) if gt["visible"] else (
        (240, 180, 0) if gt["in_frustum"] else (230, 40, 40))
    if uv is not None:
        u, v = uv
        if -W <= u <= 2 * W and -H <= v <= 2 * H:
            r = 6
            d.ellipse([u - r, v - r, u + r, v + r], outline=color, width=2)
            d.line([u - r - 4, v, u + r + 4, v], fill=color, width=1)
            d.line([u, v - r - 4, u, v + r + 4], fill=color, width=1)
    lines = [
        f"yaw={np.degrees(yaw):+6.1f}  dist={gt['dist']:.2f}m",
        f"frustum={int(gt['in_frustum'])} unocc={int(gt['unoccluded'])} VIS={int(gt['visible'])}",
        f"bearing_h={np.degrees(gt['bearing_h']):+6.1f}",
    ]
    for i, ln in enumerate(lines):
        d.text((4, 4 + 12 * i), ln, fill=color)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="kitchen_01",
                   help="Scenario id under the robot's scenarios/ dir (default: kitchen_01)")
    p.add_argument("--robot", default="go2", choices=list(_ROBOT_TO_MODEL.keys()))
    p.add_argument("--output_dir", default=None,
                   help="Where to write annotated frames + trace.jsonl "
                        "(default: ./gt_validate_<scenario>)")
    p.add_argument("--n_yaws", type=int, default=36, help="Yaw samples over 360 deg")
    p.add_argument("--render_size", type=int, default=336, help="Square render size (px)")
    p.add_argument("--margin_deg", type=float, default=0.0, help="Frustum padding (deg)")
    args = p.parse_args()

    W = H = args.render_size
    out_dir = args.output_dir or os.path.abspath(f"gt_validate_{args.scenario}")
    os.makedirs(out_dir, exist_ok=True)

    robot_xml = _robot_xml_path(args.robot)
    meta = _parse_scenario_md(os.path.join(_scenarios_dir(args.robot), args.scenario))
    target_body_name = meta["target_body_name"]
    print(f"Scenario        : {args.scenario}  (target body '{target_body_name}', "
          f"type '{meta['target_type']}', difficulty '{meta['difficulty']}')")

    copy_path = create_scenario_xml_copy(robot_xml, args.scenario, suffix="gtvalidate")
    try:
        model = mujoco.MjModel.from_xml_path(copy_path)
        # Offscreen buffer must be at least the render size.
        model.vis.global_.offwidth = max(W, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(H, model.vis.global_.offheight)

        data = mujoco.MjData(model)
        cam_id = resolve_cam_id(model)
        if cam_id < 0:
            raise RuntimeError("Camera 'egocentric_cam' not found in composed model.")
        target_body_id = _target_body_id(model, target_body_name)
        if target_body_id < 0:
            raise RuntimeError(f"Target body '{target_body_name}' not found.")
        target_geom_ids = subtree_geom_ids(model, target_body_id)
        print(f"Camera id       : {cam_id} (fovy={float(model.cam_fovy[cam_id]):.1f} deg)")
        print(f"Target body id  : {target_body_id}  subtree_geoms={sorted(target_geom_ids)}")

        renderer = mujoco.Renderer(model, height=H, width=W)
        base = _base_qpos(model)

        trace = []
        bad_projection = 0
        for k in range(args.n_yaws):
            yaw = -np.pi + 2.0 * np.pi * k / args.n_yaws
            data.qpos[:] = base
            data.qpos[3:7] = _yaw_quat(yaw)
            mujoco.mj_forward(model, data)

            target_xyz = target_point(model, data, target_body_id, target_geom_ids)
            gt = target_visible_gt(model, data, cam_id, target_geom_ids, target_xyz,
                                   render_wh=(W, H), margin_deg=args.margin_deg)
            uv = project_to_pixel(model, data, cam_id, target_xyz, render_wh=(W, H))

            # Consistency: anything in-frustum must project inside the image.
            if gt["in_frustum"] and uv is not None:
                u, v = uv
                if not (0 <= u <= W and 0 <= v <= H):
                    bad_projection += 1
                    print(f"  [WARN] yaw={np.degrees(yaw):+.1f}: in_frustum but "
                          f"projects to ({u:.0f},{v:.0f}) outside [0,{W}]x[0,{H}]")

            renderer.update_scene(data, camera=cam_id)
            img = renderer.render()
            tag = "VIS" if gt["visible"] else ("FR" if gt["in_frustum"] else "no")
            _annotate(img, gt, uv, yaw, (W, H)).save(
                os.path.join(out_dir, f"yaw_{k:03d}_{int(round(np.degrees(yaw))):+04d}_{tag}.png"))
            trace.append({"k": k, "yaw": float(yaw), **gt})

        with open(os.path.join(out_dir, "trace.jsonl"), "w") as f:
            for rec in trace:
                f.write(json.dumps(rec) + "\n")

        n_frust = sum(t["in_frustum"] for t in trace)
        n_vis = sum(t["visible"] for t in trace)
        n_occ = sum(1 for t in trace if t["in_frustum"] and not t["unoccluded"])
        print("-" * 60)
        print(f"Yaw samples      : {args.n_yaws}")
        print(f"In frustum       : {n_frust}")
        print(f"  - visible       : {n_vis}")
        print(f"  - occluded      : {n_occ}   (in frustum but a non-target geom blocks)")
        print(f"Projection warns : {bad_projection}")
        print(f"Frames + trace   : {out_dir}")
        print("-" * 60)
        print("EYEBALL CHECK: open the *_VIS.png frames — the target should be in view "
              "where the marker is; *_FR (frustum-but-occluded) frames should show the "
              "target hidden behind the divider/occluder.")
        if n_frust == 0:
            print("[WARN] target never entered the frustum on this sweep — check the "
                  "spawn pose / scenario, or increase --n_yaws.")
        if bad_projection:
            print(f"[FAIL] {bad_projection} frustum/projection mismatches — frustum math "
                  "and pinhole projection disagree; investigate before trusting GT.")
    finally:
        try:
            remove_scenario_xml_copy(copy_path)
        except Exception as e:
            print(f"[cleanup] could not remove {copy_path}: {e}")


if __name__ == "__main__":
    main()

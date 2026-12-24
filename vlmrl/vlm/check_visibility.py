"""Check by eye when the simulator says the target is in view.

    python -m vlmrl.vlm.check_visibility --scenario kitchen_01

Turns the robot on the spot and saves what its camera sees at every angle, with the simulator's
verdict drawn on top. A picture named VIS should show the target under the marker. One named FR
points at the target, but something should be in the way.
"""

import argparse
import json
import os

import mujoco
import numpy as np
from loco_mujoco.algorithms.gt_visibility import (
    project_to_pixel,
    resolve_cam_id,
    subtree_geom_ids,
    target_point,
    target_visible_gt,
)
from PIL import Image, ImageDraw

from vlmrl.scenes import ROBOTS, read_scene, robot_in_scene

GREEN, AMBER, RED = (0, 220, 0), (240, 180, 0), (230, 40, 40)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check by eye when the simulator says the target is in view.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("--scenario", default="kitchen_01", help="name of the scene")
    add("--robot", default="go2", choices=sorted(ROBOTS), help="robot that looks")
    add("--output_dir", help="for the pictures and trace.jsonl, named after the scene if left out")
    add("--n_yaws", type=int, default=36, help="angles in a full turn")
    add("--render_size", type=int, default=336, help="width and height of a picture in pixels")
    return parser.parse_args()


def load_scene(robot, name):
    """The MuJoCo model of a scene, and the body id of its target."""
    with robot_in_scene(robot, name, os.getpid()) as robot_file:
        model = mujoco.MjModel.from_xml_path(str(robot_file))
    return model, model.body(read_scene(robot, name)["target_body_name"]).id


def turn_robot(model, data, yaw):
    """Put the robot in its starting pose, facing `yaw` radians."""
    data.qpos[:] = model.key_qpos[0] if model.nkey else model.qpos0
    data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)


def annotate(picture, verdict, pixel, yaw):
    """Mark where the target should be, and write the verdict in the corner."""
    image = Image.fromarray(picture)
    draw = ImageDraw.Draw(image)
    inside, clear, visible = (int(verdict[k]) for k in ("in_frustum", "unoccluded", "visible"))
    color = GREEN if visible else AMBER if inside else RED
    # When the target is right beside the camera, its pixel is too far away to draw.
    if pixel is not None and max(abs(pixel[0]), abs(pixel[1])) < 2 * image.width:
        x, y = pixel
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=color, width=2)
        draw.line([x - 10, y, x + 10, y], fill=color)
        draw.line([x, y - 10, x, y + 10], fill=color)
    lines = [
        f"yaw={np.degrees(yaw):+6.1f}  dist={verdict['dist']:.2f}m",
        f"frustum={inside} unocc={clear} VIS={visible}",
        f"bearing_h={np.degrees(verdict['bearing_h']):+6.1f}",
    ]
    for row, line in enumerate(lines):
        draw.text((4, 4 + 12 * row), line, fill=color)
    return image


def sweep(model, target_id, n_yaws, size, folder):
    """Save a picture at every angle and return the simulator's verdicts."""
    data = mujoco.MjData(model)
    geoms = subtree_geom_ids(model, target_id)
    camera = resolve_cam_id(model)
    if camera < 0:
        raise ValueError("The robot has no camera to look through")
    model.vis.global_.offwidth = model.vis.global_.offheight = size
    trace = []
    with mujoco.Renderer(model, height=size, width=size) as renderer:
        for k in range(n_yaws):
            yaw = -np.pi + 2 * np.pi * k / n_yaws
            degrees = round(np.degrees(yaw))
            turn_robot(model, data, yaw)
            point = target_point(model, data, target_id, geoms)
            verdict = target_visible_gt(model, data, camera, geoms, point, render_wh=(size, size))
            pixel = project_to_pixel(model, data, camera, point, render_wh=(size, size))
            in_picture = pixel is not None and 0 <= min(pixel) <= max(pixel) <= size
            if verdict["in_frustum"] and not in_picture:
                print(f"{degrees} degrees: said to be in view, but {pixel} is outside the picture")
            renderer.update_scene(data, camera)
            picture = annotate(renderer.render(), verdict, pixel, yaw)
            label = "VIS" if verdict["visible"] else "FR" if verdict["in_frustum"] else "no"
            picture.save(os.path.join(folder, f"yaw_{k:03d}_{degrees:+04d}_{label}.png"))
            trace.append({"k": k, "yaw": yaw, **verdict})
    return trace


def main():
    args = parse_args()
    folder = args.output_dir or f"outputs/check_visibility_{args.scenario}"
    os.makedirs(folder, exist_ok=True)
    model, target_id = load_scene(args.robot, args.scenario)
    trace = sweep(model, target_id, args.n_yaws, args.render_size, folder)
    with open(os.path.join(folder, "trace.jsonl"), "w") as file:
        file.writelines(json.dumps(verdict) + "\n" for verdict in trace)
    visible = sum(verdict["visible"] for verdict in trace)
    hidden = sum(verdict["in_frustum"] and not verdict["unoccluded"] for verdict in trace)
    print(f"{args.scenario}: visible at {visible} of {len(trace)} angles, hidden at {hidden}.")
    print(f"Pictures and trace.jsonl are in {folder}")


if __name__ == "__main__":
    main()

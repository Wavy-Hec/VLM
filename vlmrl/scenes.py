"""Find the simulator's scenes, read what each one asks for, and put a robot in one."""

import re
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path

ROBOTS = {"go2": ("unitree_go2", "go2.xml"), "g1": ("unitree_g1", "g1.xml")}
TARGET_TYPES = ["chair", "couch", "bookshelf", "table", "cardboard_box", "trash_can"]
SCENE_INCLUDE = re.compile(r'<include\s+file="\./scenarios/[^"]+/scene_room\.xml"\s*/>')


def models_dir() -> Path:
    """The simulator's folder of robots and scenes."""
    # An editable install can be made of links, so follow them to the folder that has every scene.
    return Path(find_spec("loco_mujoco").origin).resolve().parent / "models"


def robot_xml(robot) -> Path:
    folder, file = ROBOTS[robot]
    return models_dir() / folder / file


def scene_dir(robot, name) -> Path:
    return robot_xml(robot).parent / "scenarios" / name


def scene_names(robot) -> list[str]:
    """Every scene of a robot: one target type after another, then the scenes with other names."""
    folders = (robot_xml(robot).parent / "scenarios").iterdir()
    names = sorted(folder.name for folder in folders if folder.is_dir())
    by_type = [name for kind in TARGET_TYPES for name in names if name.startswith(kind + "_")]
    return by_type + [name for name in names if name not in by_type]


def choose_scenes(robot, wanted):
    """The scenes named in a comma-separated list, or all of them, always in the same order."""
    names = scene_names(robot)
    if wanted is None:
        return names
    wanted = {name.strip() for name in wanted.split(",")}
    unknown = wanted - set(names)
    if unknown:
        raise ValueError(f"Unknown scenes {sorted(unknown)}. Choose from {names}")
    return [name for name in names if name in wanted]


def read_scene(robot, name) -> dict:
    """The target, difficulty and distance written in a scene's scenario.md."""
    notes = scene_dir(robot, name) / "scenario.md"
    fields = dict(re.findall(r"- ([^:\n]+):\s*`([^`]+)`", notes.read_text()))
    if not {"Target type", "Target body name"} <= fields.keys():
        raise ValueError(f"{notes} does not name a target")
    return {
        "target_type": fields["Target type"],
        "target_body_name": fields["Target body name"],
        "difficulty": fields.get("Difficulty", "unknown"),
        "distance": fields.get("Distance bucket", "unknown"),
    }


def swap_scene(robot_file, include) -> str:
    """The robot's XML as text, with another file included in place of its scene."""
    line = f'<include file="{include}" />'
    text, swapped = SCENE_INCLUDE.subn(line, robot_file.read_text(), count=1)
    if not swapped:
        raise ValueError(f"{robot_file} does not include a scene")
    return text


@contextmanager
def robot_in_scene(robot, name, tag):
    """Yield a copy of the robot's XML that includes this scene, and delete it afterwards.

    The tag goes into the file name, so that two jobs don't overwrite each other's copy.
    """
    original = robot_xml(robot)
    # The paths inside the XML are relative, so the copy has to sit next to the original.
    copy = original.with_stem(f"{original.stem}_{tag}")
    copy.write_text(swap_scene(original, f"./scenarios/{name}/scene_room.xml"))
    try:
        yield copy
    finally:
        copy.unlink(missing_ok=True)

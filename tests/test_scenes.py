"""Finding, reading and loading scenes, with a made-up models folder."""

import pytest

from vlmrl import scenes

SCENE_NOTES = """# chair_02

- Target type: `chair`
- Target body name: `chair_target`
- Distance bucket: `near`
- Difficulty: `easy`
"""
ROBOT = """<mujoco>
  <include file="../common/scene.xml" />
  <include file="./scenarios/FT7_B_08/scene_room.xml" />
</mujoco>
"""


@pytest.fixture
def go2(tmp_path, monkeypatch):
    folder = tmp_path / "unitree_go2"
    for name in ["kitchen_01", "chair_10", "chair_02", "couch_01"]:
        scene = folder / "scenarios" / name
        scene.mkdir(parents=True)
        (scene / "scenario.md").write_text(SCENE_NOTES)
        (scene / "scene_room.xml").write_text("<mujoco/>")
    (folder / "scenarios" / "README.md").write_text("Not a scene.")
    (folder / "go2.xml").write_text(ROBOT)
    monkeypatch.setattr(scenes, "models_dir", lambda: tmp_path)
    return folder


def test_scenes_come_in_a_fixed_order(go2):
    assert scenes.scene_names("go2") == ["chair_02", "chair_10", "couch_01", "kitchen_01"]


def test_picks_the_scenes_it_is_asked_for(go2):
    assert scenes.choose_scenes("go2", "couch_01, chair_10") == ["chair_10", "couch_01"]
    assert scenes.choose_scenes("go2", None) == scenes.scene_names("go2")
    with pytest.raises(ValueError, match="sofa_01"):
        scenes.choose_scenes("go2", "sofa_01")


def test_reads_the_target_from_the_scene_notes(go2):
    assert scenes.read_scene("go2", "chair_02") == {
        "target_type": "chair",
        "target_body_name": "chair_target",
        "difficulty": "easy",
        "distance": "near",
    }


def test_robot_copy_points_at_the_scene_and_is_removed(go2):
    with scenes.robot_in_scene("go2", "chair_02", tag="test") as copy:
        text = copy.read_text()
        assert "./scenarios/chair_02/scene_room.xml" in text
        assert "FT7_B_08" not in text
        assert "../common/scene.xml" in text
    assert not copy.exists()
    assert (go2 / "go2.xml").read_text() == ROBOT

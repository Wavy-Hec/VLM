"""What each navigator does in one look, with a stand-in for Qwen."""

import json

import numpy as np
import pytest

from vlmrl.vlm.navigators import make_navigator

STOP_WHEN_HIDDEN = ["huggingface", "twopass", "history", "history_single"]
SEARCH_WHEN_HIDDEN = ["search", "search_structured"]
EVERY_KIND = STOP_WHEN_HIDDEN + SEARCH_WHEN_HIDDEN

FRAME = np.zeros((8, 8, 3), np.uint8)


class FakeQwen:
    """Gives one answer with every field in it, and remembers what it was asked."""

    def __init__(self, visible=True, blocked=False, turn=0.0, box_bottom=500):
        self.visible = visible
        self.blocked = blocked
        self.turn = turn
        self.box_bottom = box_bottom
        self.asked = []

    def ask(self, images, prompt):
        self.asked.append((len(images), prompt))
        return json.dumps(
            {
                "target_visible": self.visible,
                "object_blocking": self.blocked,
                "heading_change": self.turn,
                "bbox_2d": [400, 300, 600, self.box_bottom],
                "action": "left" if self.turn < 0 else "straight",
            }
        )


def start(kind, qwen, **options):
    navigator = make_navigator(kind, qwen, **options)
    navigator.start_episode("chair")
    return navigator


def look(navigator, heading_deg=0):
    return navigator.predict_goal(FRAME, current_heading=np.radians(heading_deg))


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_walks_toward_a_target_it_can_see(kind):
    goal = look(start(kind, FakeQwen(turn=0.5)), heading_deg=90)
    assert goal["vel_x"] == 1.0
    assert np.degrees(goal["heading"]) == pytest.approx(90 - 22.5)
    assert not goal["stop"]


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_stops_next_to_the_target(kind):
    goal = look(start(kind, FakeQwen(box_bottom=900)))
    assert goal["stop"]
    assert goal["vel_x"] == 0


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_slows_down_to_turn_around_something(kind):
    goal = look(start(kind, FakeQwen(blocked=True, turn=1.0)))
    assert goal["vel_x"] == pytest.approx(0.35)


@pytest.mark.parametrize("kind", STOP_WHEN_HIDDEN)
def test_stops_when_the_target_is_hidden(kind):
    assert look(start(kind, FakeQwen(visible=False)))["stop"]


@pytest.mark.parametrize("kind", SEARCH_WHEN_HIDDEN)
def test_searches_until_it_runs_out_of_looks(kind):
    navigator = start(kind, FakeQwen(visible=False, turn=-0.5), max_search_steps=2)
    first, second, third = look(navigator), look(navigator), look(navigator)
    assert first["vel_x"] == second["vel_x"] == 0.3
    assert first["heading"] > 0
    assert third["stop"]


def test_history_shows_qwen_the_earlier_frames():
    qwen = FakeQwen()
    navigator = start("history_single", qwen, history_size=2)
    for _ in range(4):
        look(navigator)
    assert [images for images, _ in qwen.asked[::3]] == [1, 2, 3, 3]


def last_seen_note(qwen):
    prompt = qwen.asked[-1][1]
    return next(line for line in prompt.splitlines() if "last seen toward" in line)


def lose_the_chair(**options):
    """See the chair straight ahead, then lose it after turning 90 degrees left."""
    qwen = FakeQwen()
    navigator = start("search_structured", qwen, **options)
    look(navigator, heading_deg=0)
    qwen.visible = False
    look(navigator, heading_deg=90)
    return navigator, qwen


def test_notes_say_where_the_target_was_last_seen():
    _, qwen = lose_the_chair()
    assert last_seen_note(qwen) == "- The chair was last seen toward: 90 deg right"


def test_note_is_crossed_out_when_the_target_is_gone():
    navigator, qwen = lose_the_chair()
    look(navigator, heading_deg=10)
    assert navigator.last_seen_bearing is None
    assert last_seen_note(qwen) == "- The chair was last seen toward: never seen yet"


def test_note_stays_without_invalidation():
    navigator, qwen = lose_the_chair(invalidation=False)
    look(navigator, heading_deg=0)
    assert last_seen_note(qwen) == "- The chair was last seen toward: straight ahead"


def test_memoryless_notes_are_blank():
    _, qwen = lose_the_chair(memoryless=True)
    prompt = qwen.asked[-1][1]
    assert "already explored: none yet" in prompt
    assert last_seen_note(qwen) == "- The chair was last seen toward: never seen yet"


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_a_new_episode_forgets_the_last_one(kind):
    qwen = FakeQwen(visible=False)
    navigator = start(kind, qwen)
    fresh = look(navigator, heading_deg=0)
    asked_when_fresh = list(qwen.asked)
    qwen.visible, qwen.turn = True, 0.7
    look(navigator, heading_deg=40)
    look(navigator, heading_deg=80)

    navigator.start_episode("chair")
    qwen.visible, qwen.turn, qwen.asked = False, 0.0, []
    assert look(navigator, heading_deg=0) == fresh
    assert qwen.asked == asked_when_fresh

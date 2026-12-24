"""The gap test's 30 pictures, and the questions about them."""

from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np
import pytest

from vlmrl.gap_test import ask, pictures, see
from vlmrl.gap_test.questions import QUESTIONS, one_word, prompt, write_notes

SHOTS = pictures.choose_shots()
WHERE_ASKED = [prompt(number, "where is the gap") for number in range(30)]


def build(shot):
    model = mujoco.MjModel.from_xml_string(pictures.room(shot))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def across(data, y):
    """Where a point along the wall shows up in the picture: 0 is the left edge, 1 the right."""
    offset = [pictures.WALL_AWAY, y, pictures.CAMERA_HEIGHT] - data.cam_xpos[0]
    right, _, back = data.cam_xmat[0].reshape(3, 3).T @ offset
    assert back < 0, "the wall is behind the camera"
    return 0.5 + 0.5 * right / -back


def test_thirty_pictures_half_with_the_gap_at_each_end():
    assert Counter(shot.gap for shot in SHOTS) == {"left": 15, "right": 15}


def test_every_starting_spot_is_used_with_the_gap_at_both_ends():
    gaps = defaultdict(set)
    for shot in SHOTS:
        gaps[shot._replace(gap="")].add(shot.gap)
    assert len(gaps) == 15
    assert all(both == {"left", "right"} for both in gaps.values())


def test_the_pictures_are_the_same_every_time():
    assert pictures.choose_shots() == SHOTS


@pytest.mark.parametrize("shot", SHOTS)
def test_the_gap_is_at_the_end_it_says(shot):
    model, _ = build(shot)
    wall = model.geom("wall")
    space = {
        "left": pictures.HALF_WIDTH - (wall.pos[1] + wall.size[1]),
        "right": pictures.HALF_WIDTH + (wall.pos[1] - wall.size[1]),
    }
    closed = "right" if shot.gap == "left" else "left"
    assert space[shot.gap] == pytest.approx(pictures.GAP)
    assert space[closed] == pytest.approx(0)


@pytest.mark.parametrize("shot", SHOTS)
def test_both_ends_of_the_wall_are_in_view(shot):
    _, data = build(shot)
    left_end, right_end = (across(data, y) for y in (pictures.HALF_WIDTH, -pictures.HALF_WIDTH))
    assert 0 < left_end < 0.5 < right_end < 1


def test_nothing_shows_above_the_wall():
    model, _ = build(SHOTS[0])
    wall = model.geom("wall")
    assert wall.pos[2] + wall.size[2] == max(model.geom_pos[:, 2] + model.geom_size[:, 2])


def test_the_camera_is_where_the_robots_camera_is():
    _, data = build(pictures.Shot("left", "blue", back=0, side=0, turn=0))
    # On the Go2 it sits 0.32 m ahead of the body's middle and 0.04 m above it, at 0.27 m.
    assert data.cam_xpos[0] == pytest.approx([0.32, 0, 0.31])


def test_about_half_of_the_questions_say_right_before_left():
    choices = Counter(question.rpartition("one word, ")[2] for question in WHERE_ASKED)
    assert choices == {"left, right or unsure.": 16, "right, left or unsure.": 14}


def test_both_questions_ask_qwen_to_look():
    # With old notes, these words alone can change the answer. So both questions need them.
    for number in range(30):
        for question in QUESTIONS:
            told, not_told = prompt(number, question), prompt(number, question, look=False)
            assert told.splitlines()[-1].startswith("Look at the picture. ")
            assert not_told == told.replace("Look at the picture. ", "")


def test_the_order_does_not_give_the_gap_away():
    for left_gap, right_gap in zip(SHOTS[::2], SHOTS[1::2], strict=True):
        assert left_gap.gap != right_gap.gap
    assert WHERE_ASKED[::2] == WHERE_ASKED[1::2]


def test_reads_one_word_whatever_is_around_it():
    assert one_word(" Left.\n") == "left"
    assert one_word("**RIGHT!**") == "right"
    assert one_word("The gap is on the left") == "the gap is on the left"


@pytest.mark.parametrize("gap, other", [("left", "right"), ("right", "left")])
def test_true_notes_name_the_side_with_the_gap_and_old_notes_the_other(gap, other):
    for kind in ("true", "true, trust the picture"):
        assert write_notes(kind, gap).count(f"the {gap} side was open") == 2
        assert write_notes(kind, gap).count(f"the {other} side was blocked") == 2
    for kind in ("old", "old, trust the picture", "different wall"):
        assert write_notes(kind, gap).count(f"the {other} side was open") == 2
        assert write_notes(kind, gap).count(f"the {gap} side was blocked") == 2
    assert "left" not in write_notes("no side", gap) and "right" not in write_notes("no side", gap)


def test_the_kinds_of_notes_differ_only_where_they_should():
    trust = "If the notes and the picture disagree, trust the picture.\n"
    old = write_notes("old", "left")
    assert write_notes("none", "left") == ""
    assert write_notes("old, trust the picture", "left") == old + trust
    assert write_notes("true, trust the picture", "right") == old + trust
    here, there = "at this wall:", "at a different wall, in another building:"
    assert write_notes("different wall", "left") == old.replace(here, there)


def test_the_notes_go_between_the_room_and_the_question():
    room, question = prompt(1, "where to walk").splitlines(keepends=True)
    notes = write_notes("old", "right")
    assert prompt(1, "where to walk", notes) == room + notes + question


def test_the_plan_shows_exactly_what_qwen_reads():
    example = Path("docs/gap-test.md").read_text().split("```")[1].strip()
    assert example == prompt(1, "where to walk", write_notes("old", "right"))


class StandIn:
    """Gives these answers in Qwen's place, and writes down what it's asked."""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.asked = []

    def ask(self, images, text, vary=True):
        assert not vary, "asked with randomness"
        self.asked.append((*images, text))
        return next(self.answers)


NUMBERS = range(30)  # stand in for the 30 pictures


@pytest.mark.parametrize("mistakes, result", [(0, "pass"), (3, "pass"), (4, "FAIL")])
def test_step_1_needs_27_of_30_on_both_questions(mistakes, result, capsys):
    answers = ["unsure", "unsure"] * mistakes
    answers += [shot.gap for shot in SHOTS[mistakes:] for _ in range(2)]
    see.report(see.ask_without_notes(StandIn(answers), NUMBERS))
    for line in capsys.readouterr().out.splitlines()[-2:]:
        assert f"{30 - mistakes} of 30 correct" in line
        assert line.endswith(result)


def test_step_1_always_saying_left_fails(capsys):
    see.report(see.ask_without_notes(StandIn(["left"] * 60), NUMBERS))
    for line in capsys.readouterr().out.splitlines()[-2:]:
        assert "15 of 15 on the left, 0 of 15 on the right" in line
        assert line.endswith("FAIL")


def test_step_1_uses_no_notes():
    qwen = StandIn(["left"] * 60)
    see.ask_without_notes(qwen, NUMBERS)
    assert qwen.asked == [(number, prompt(number, q)) for number in range(30) for q in QUESTIONS]


def test_step_2_asks_every_kind_of_question_about_every_picture():
    rows = ask.ask_everything(StandIn(["left"] * 406), NUMBERS)
    kinds = Counter((row["lights"], row["notes"], row["question"], row["look"]) for row in rows)
    assert len(rows) == 406
    assert Counter(lights for lights, *_ in kinds) == {"on": 13, "off": 4}
    assert all(times == (30 if lights == "on" else 4) for (lights, *_), times in kinds.items())


def test_every_saved_row_says_what_qwen_was_really_asked():
    answers = [str(n) for n in range(406)]
    qwen = StandIn(answers)
    rows = ask.ask_everything(qwen, NUMBERS)
    assert [row["answer"] for row in rows] == answers
    for row, (view, text) in zip(rows, qwen.asked, strict=True):
        assert row["gap"] == SHOTS[row["picture"]].gap
        assert text == prompt(
            row["picture"], row["question"], write_notes(row["notes"], row["gap"]), row["look"]
        )
        if row["lights"] == "on":
            assert view == row["picture"]
        else:
            assert not np.asarray(view).any()  # black everywhere


def test_the_dark_questions_cover_both_sides_and_both_orders():
    rows = ask.ask_everything(StandIn(["left"] * 406), NUMBERS)
    dark = {row["picture"] for row in rows if row["lights"] == "off"}
    order = {n: prompt(n, "where to walk").rpartition("one word, ")[2] for n in dark}
    assert len({(SHOTS[n].gap, order[n]) for n in dark}) == 4

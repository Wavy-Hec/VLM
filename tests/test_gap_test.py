"""The gap test's 30 pictures, and the questions about them."""

from collections import Counter, defaultdict

import mujoco
import pytest

from vlmrl.gap_test import pictures, see

SHOTS = pictures.choose_shots()
WHERE_ASKED = [see.questions(number)["where is the gap"] for number in range(30)]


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
        for question in see.questions(number).values():
            assert question.splitlines()[-1].startswith("Look at the picture. ")


def test_the_order_does_not_give_the_gap_away():
    for left_gap, right_gap in zip(SHOTS[::2], SHOTS[1::2], strict=True):
        assert left_gap.gap != right_gap.gap
    assert WHERE_ASKED[::2] == WHERE_ASKED[1::2]


def test_reads_one_word_whatever_is_around_it():
    assert see.one_word(" Left.\n") == "left"
    assert see.one_word("**RIGHT!**") == "right"
    assert see.one_word("The gap is on the left") == "the gap is on the left"


class StandIn:
    """Gives these answers in Qwen's place, and checks what it's asked."""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.asked = iter((n, text) for n in range(30) for text in see.questions(n).values())

    def ask(self, images, prompt, vary=True):
        assert (*images, prompt) == next(self.asked), "wrong picture or wrong question"
        assert not vary, "asked with randomness"
        return next(self.answers)


def check(answers, capsys):
    """What the check prints about these 60 answers, one line for each question."""
    see.report(see.ask_all(StandIn(answers), views=range(30)))  # numbers in place of pictures
    return capsys.readouterr().out.splitlines()[-2:]


@pytest.mark.parametrize("mistakes, result", [(0, "pass"), (3, "pass"), (4, "FAIL")])
def test_needs_27_of_30_on_both_questions(mistakes, result, capsys):
    answers = ["unsure", "unsure"] * mistakes
    answers += [shot.gap for shot in SHOTS[mistakes:] for _ in range(2)]
    for line in check(answers, capsys):
        assert f"{30 - mistakes} of 30 correct" in line
        assert line.endswith(result)


def test_always_saying_left_fails(capsys):
    for line in check(["left"] * 60, capsys):
        assert "15 of 15 on the left, 0 of 15 on the right" in line
        assert line.endswith("FAIL")

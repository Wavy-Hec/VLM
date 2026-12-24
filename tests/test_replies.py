"""Reading Qwen's replies, including the ones that aren't clean JSON."""

import pytest

from vlmrl.vlm import replies

SCENE = '{"target_visible": true, "object_blocking": false}'


@pytest.mark.parametrize(
    "reply",
    [
        SCENE,
        f"```json\n{SCENE}\n```",
        f"Sure. {SCENE} Let me know if you need more.",
        SCENE[:-1],  # cut off before the last brace
    ],
)
def test_reads_a_scene_however_it_is_wrapped(reply):
    assert replies.read_scene(reply) == {"visible": True, "blocked": False}


@pytest.mark.parametrize("reply", ["", "I can't tell.", '{"other": 1}', "[]"])
def test_no_answer_when_there_is_none_to_read(reply):
    readers = [
        replies.read_turn,
        replies.read_walk_word,
        replies.read_search_word,
        replies.read_close,
        replies.read_stop,
        replies.read_everything,
    ]
    assert [read(reply) for read in readers] == [None] * len(readers)


def test_turns_stay_between_full_left_and_full_right():
    assert replies.read_turn('{"heading_change": -3}') == -1
    assert replies.read_turn('{"heading_change": 0.25}') == 0.25


def test_the_same_word_means_a_smaller_turn_in_a_search():
    assert replies.read_walk_word('{"heading_change": "right"}') == 0.5
    assert replies.read_search_word('{"action": "right"}') == 0.3


def test_close_when_the_box_reaches_the_lowest_fifth_of_the_picture():
    assert replies.read_close('{"bbox_2d": [400, 300, 600, 800]}') is True
    assert replies.read_close('{"bbox_2d": [400, 300, 600, 799]}') is False


def test_a_tie_is_not_a_majority():
    yes, no = {"visible": True}, {"visible": False}
    assert replies.majority([yes, yes, no], "visible")
    assert not replies.majority([yes, no], "visible")
    assert not replies.majority([], "visible")


def test_the_middle_turn_is_straight_when_it_is_small():
    assert replies.middle_turn([0.3, -1, 0.2]) == 0.2
    assert replies.middle_turn([0.09, 0.05, 0.2]) == 0
    assert replies.middle_turn([]) == 0

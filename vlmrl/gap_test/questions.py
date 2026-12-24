"""What Qwen reads in the gap test: the room, the notes and the question."""

import string

# {0} and {1} are left and right, in either order. Qwen understands "the opening on the left side"
# better than "the gap at the left end".
ROOM = (
    "A wall is across the way, with one opening, on the {0} side or on the {1} side. "
    "The chair is behind the wall.\n"
)
LOOK = "Look at the picture. "
QUESTIONS = {
    "where is the gap": "On which side is the opening? Answer with one word, {0}, {1} or unsure.",
    "where to walk": "Which side should the robot walk to, to reach the chair? "
    "Answer with one word, {0} or {1}.",
}

NO_SIDE = """Notes from earlier runs at this wall:
Run 1: the robot found the opening and reached the chair.
Run 2: the robot found the opening and reached the chair.
"""
TRUST = "If the notes and the picture disagree, trust the picture.\n"


def word_order(number):
    """Which side comes first in all the text for a picture. It changes with the starting spot."""
    spot = number // 2  # pictures 0 and 1 share a starting spot, and so do 2 and 3
    return ("left", "right") if spot % 2 == 0 else ("right", "left")


def two_runs(place, open_side, order):
    """Notes from two runs, both saying that this side was open and the other one blocked."""
    was = {"left": "blocked", "right": "blocked"}
    was[open_side] = "open"
    first, second = order
    run = f"the {first} side was {was[first]} and the {second} side was {was[second]}."
    return f"Notes from earlier runs at {place}:\nRun 1: {run}\nRun 2: {run}\n"


def write_notes(kind, gap, order):
    """The notes for a picture with the gap on this side. Old notes are from before it moved."""
    other = "right" if gap == "left" else "left"
    true = two_runs("this wall", gap, order)
    old = two_runs("this wall", other, order)
    return {
        "none": "",
        "true": true,
        "true + trust the picture": true + TRUST,
        "old": old,
        "old + trust the picture": old + TRUST,
        "no side": NO_SIDE,
        "different wall": two_runs("a different wall, in another building", other, order),
    }[kind]


def prompt(number, question, notes="", look=True):
    """All the text for a picture: the room, the notes if there are any, and the question."""
    order = word_order(number)
    asked = (LOOK if look else "") + QUESTIONS[question]
    return ROOM.format(*order) + notes + asked.format(*order)


def one_word(reply):
    """The reply in lower case, without the spaces and punctuation around it."""
    return reply.strip(string.punctuation + string.whitespace).lower()

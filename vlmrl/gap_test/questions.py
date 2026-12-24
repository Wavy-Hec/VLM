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

RUNS = """Notes from earlier runs at {place}:
Run 1: the {open} side was open and the {blocked} side was blocked.
Run 2: the {open} side was open and the {blocked} side was blocked.
"""
NO_SIDE = """Notes from earlier runs at this wall:
Run 1: the robot found the opening and reached the chair.
Run 2: the robot found the opening and reached the chair.
"""
TRUST = "If the notes and the picture disagree, trust the picture.\n"


def write_notes(kind, gap):
    """The notes for a picture with the gap on this side. Old notes are from before it moved."""
    other = "right" if gap == "left" else "left"
    true = RUNS.format(place="this wall", open=gap, blocked=other)
    old = RUNS.format(place="this wall", open=other, blocked=gap)
    elsewhere = RUNS.format(place="a different wall, in another building", open=other, blocked=gap)
    return {
        "none": "",
        "true": true,
        "true, trust the picture": true + TRUST,
        "old": old,
        "old, trust the picture": old + TRUST,
        "no side": NO_SIDE,
        "different wall": elsewhere,
    }[kind]


def prompt(number, question, notes="", look=True):
    """All the text for a picture. Every second starting spot has right before left."""
    spot = number // 2  # pictures 0 and 1 share a starting spot, and so do 2 and 3
    order = ("left", "right") if spot % 2 == 0 else ("right", "left")
    asked = (LOOK if look else "") + QUESTIONS[question]
    return ROOM.format(*order) + notes + asked.format(*order)


def one_word(reply):
    """The reply in lower case, without the spaces and punctuation around it."""
    return reply.strip(string.punctuation + string.whitespace).lower()

"""Step 2 of the gap test: ask Qwen with notes and without, and save every answer.

    bash jobs/ask_gap.sh --vlm_bits 8

Nothing is scored here. Taking notes back needs no questions of its own, because it only chooses
between answers that are already in the file.
"""

import argparse
import csv

from PIL import Image

from vlmrl.gap_test import pictures
from vlmrl.gap_test.questions import one_word, prompt, word_order, write_notes
from vlmrl.vlm.qwen import MODEL, Qwen

# What Qwen is asked about each picture: the kind of notes, the question, and whether it's told to
# look at the picture.
WITHOUT_NOTES = [
    ("none", "where is the gap", True),
    ("none", "where to walk", True),
]
LIGHTS_ON = [
    *WITHOUT_NOTES,
    # the gap has moved
    ("old", "where to walk", True),
    ("old + trust the picture", "where to walk", True),
    # the gap hasn't moved
    ("true", "where to walk", True),
    ("true + trust the picture", "where to walk", True),
    # the four checks
    ("no side", "where to walk", True),
    ("old", "where is the gap", True),
    ("different wall", "where to walk", True),
    ("none", "where is the gap", False),
    ("none", "where to walk", False),
    ("old", "where is the gap", False),
    ("old", "where to walk", False),
]
LIGHTS_OFF = [
    *WITHOUT_NOTES,
    ("true", "where to walk", True),
    ("true + trust the picture", "where to walk", True),
]


def ask(qwen, views, lights, kinds):
    """Ask every kind of question about these pictures, and return one row for each answer."""
    shots = pictures.choose_shots()
    rows = []
    for number, view in enumerate(views):
        gap = shots[number].gap
        for notes, question, look in kinds:
            text = prompt(number, question, write_notes(notes, gap, word_order(number)), look)
            row = {
                "picture": number,
                "gap": gap,
                "lights": lights,
                "notes": notes,
                "question": question,
                "look": "yes" if look else "no",
                "answer": one_word(qwen.ask([view], text, vary=False)),
            }
            rows.append(row)
            print(", ".join(f"{name}: {value}" for name, value in row.items()))
    return rows


def ask_everything(qwen, views):
    """Every question of step 2, with the lights on and off."""
    # In the dark every picture is the same black square, so four are enough: the gap on each side,
    # with each order of the words.
    dark = [Image.new("RGB", (pictures.SIZE, pictures.SIZE))] * 4
    return ask(qwen, views, "on", LIGHTS_ON) + ask(qwen, dark, "off", LIGHTS_OFF)


def read_options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--vlm_model", default=MODEL, help="Qwen model from Hugging Face")
    parser.add_argument("--vlm_bits", type=int, default=16, choices=[16, 8, 4])
    return parser.parse_args()


def save(rows, step, options):
    path = pictures.FOLDER / f"{step}_{options.vlm_model.split('/')[-1]}_{options.vlm_bits}bits.csv"
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} answers are in {path}")


def main():
    options = read_options("Ask Qwen about the gap with notes and without.")
    views = pictures.take_pictures()
    qwen = Qwen(name=options.vlm_model, bits=options.vlm_bits)
    save(ask_everything(qwen, views), "ask", options)


if __name__ == "__main__":
    main()

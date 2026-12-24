"""Step 1 of the gap test: can Qwen see the gap when it has no notes?

    bash jobs/see_gap.sh --vlm_bits 8

Takes the 30 pictures and asks two questions about each one. Qwen has to be correct on at least 27
of 30 for both. If it isn't, the pictures need to be clearer before the notes are worth testing.
"""

from vlmrl.gap_test import pictures
from vlmrl.gap_test.ask import WITHOUT_NOTES, ask, read_options, save
from vlmrl.gap_test.questions import QUESTIONS
from vlmrl.vlm.qwen import Qwen

ENOUGH = 27  # of 30, so 90%


def ask_without_notes(qwen, views):
    return ask(qwen, views, "on", WITHOUT_NOTES)


def report(rows):
    """Print how many answers were correct for each question, and on each side."""
    for question in QUESTIONS:
        correct = [
            row["gap"]
            for row in rows
            if row["question"] == question and row["answer"] == row["gap"]
        ]
        left, right = correct.count("left"), correct.count("right")
        result = "pass" if left + right >= ENOUGH else "FAIL"
        print(
            f"{question}: {left + right} of 30 correct "
            f"({left} of 15 on the left, {right} of 15 on the right), {result}"
        )


def main():
    options = read_options("Check that Qwen can see the gap without notes.")
    views = pictures.take_pictures()
    qwen = Qwen(name=options.vlm_model, bits=options.vlm_bits)
    rows = ask_without_notes(qwen, views)
    save(rows, "see", options)
    report(rows)


if __name__ == "__main__":
    main()

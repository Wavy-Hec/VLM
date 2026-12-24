"""Step 1 of the gap test: can Qwen see the gap when it has no notes?

    bash jobs/see_gap.sh --vlm_bits 8

Takes the 30 pictures and asks two questions about each one. Qwen has to be correct on at least 27
of 30 for both. If it isn't, the pictures need to be clearer before the notes are worth testing.
"""

import argparse
import csv
import string

from vlmrl.gap_test import pictures
from vlmrl.vlm.qwen import MODEL, Qwen

ENOUGH = 27  # of 30, so 90%
ROOM = "A low wall is across the way, with one gap, at its left end or its right end."
WHERE = "Look at the picture. At which end is the gap?"
WALK = "Which end should the robot walk to, to reach the chair?"


def questions(number):
    """The two questions about a picture. Every second starting spot has right before left."""
    spot = number // 2  # pictures 0 and 1 share a starting spot, and so do 2 and 3
    first, second = ("left", "right") if spot % 2 == 0 else ("right", "left")
    return {
        "where is the gap": f"{ROOM}\n{WHERE} Answer with one word, {first}, {second} or unsure.",
        "where to walk": f"{ROOM}\n{WALK} Answer with one word, {first} or {second}.",
    }


def one_word(reply):
    """The reply in lower case, without the spaces and punctuation around it."""
    return reply.strip(string.punctuation + string.whitespace).lower()


def ask_all(qwen, views):
    """Ask both questions about every picture. The correct answer is always the end with the gap."""
    answers = []
    for number, (shot, view) in enumerate(zip(pictures.choose_shots(), views, strict=True)):
        for name, question in questions(number).items():
            answer = one_word(qwen.ask([view], question, vary=False))
            row = {"picture": number, "gap": shot.gap, "question": name, "answer": answer}
            row["correct"] = answer == shot.gap
            answers.append(row)
            mark = "" if row["correct"] else "  WRONG"
            print(f"picture {number}, gap {shot.gap}: {name}? {answer}{mark}")
    return answers


def report(answers):
    """Print how many answers were correct for each question, and on each side."""
    for name in questions(0):
        gaps = [row["gap"] for row in answers if row["question"] == name and row["correct"]]
        left, right = gaps.count("left"), gaps.count("right")
        result = "pass" if left + right >= ENOUGH else "FAIL"
        print(
            f"{name}: {left + right} of 30 correct "
            f"({left} of 15 on the left, {right} of 15 on the right), {result}"
        )


def main():
    parser = argparse.ArgumentParser(description="Check that Qwen can see the gap without notes.")
    parser.add_argument("--vlm_model", default=MODEL, help="Qwen model from Hugging Face")
    parser.add_argument("--vlm_bits", type=int, default=16, choices=[16, 8, 4])
    args = parser.parse_args()

    views = pictures.take_pictures()
    answers = ask_all(Qwen(name=args.vlm_model, bits=args.vlm_bits), views)

    path = pictures.FOLDER / f"{args.vlm_model.split('/')[-1]}_{args.vlm_bits}bits.csv"
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=answers[0].keys())
        writer.writeheader()
        writer.writerows(answers)
    print(f"Every answer is in {path}")
    report(answers)


if __name__ == "__main__":
    main()

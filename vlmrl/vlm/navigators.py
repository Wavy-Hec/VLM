"""The navigators: six ways for Qwen to steer the robot, picked with --predictor.

Every few steps the simulator calls predict_goal with a camera frame and the robot's heading, and
gets back a goal for the walking policy. Each navigator's `decide` method is one look, from what is
in view to a goal that stops, steers or searches. prompts.py has the questions, and replies.py
reads the answers.
"""

import time
from collections import deque

import numpy as np

from vlmrl.vlm import prompts, replies

SAMPLES = 3  # times most questions are asked, because Qwen's answers vary
WALK_SPEED = 1.0  # m/s
SEARCH_SPEED = 0.3  # m/s, so the walking policy can carry out the turns
SLOWDOWN = 0.65  # m/s lost on a full turn when something is in the way
FULL_TURN = np.radians(45)  # what a turn of 1 means
NOTE_STEP = np.radians(30)  # the notes round directions to this
SAME_WAY = np.radians(25)  # headings closer than this count as facing the same way


def make_navigator(kind, qwen, **options):
    """Build the navigator for a --predictor name."""
    if kind == "huggingface":
        return OnePrompt(qwen, history_size=0, **options)
    if kind == "history_single":
        return OnePrompt(qwen, **options)
    if kind == "twopass":
        return ThreePrompts(qwen, history_size=0, **options)
    if kind == "history":
        return ThreePrompts(qwen, **options)
    if kind == "search":
        return FrameSearch(qwen, **options)
    if kind == "search_structured":
        return NoteSearch(qwen, **options)
    raise ValueError(f"unknown navigator: {kind}")


def angle_for(turn):
    """A turn in radians. Qwen counts right as positive, the simulator counts left."""
    return -turn * FULL_TURN


def walk_goal(speed, heading, change):
    """Walk toward a heading. `change` is the turn that takes, or 0 for straight on.

    The simulator only uses the speeds and the heading.
    """
    return dict(vel_x=speed, vel_y=0.0, heading=heading, relative_heading=change, stop=False)


def stop_goal(heading, reason):
    """Stand still until the next look, and tell the log why."""
    print("Stopping:", reason)
    return dict(vel_x=0.0, vel_y=0.0, heading=heading, relative_heading=0.0, stop=True)


class Navigator:
    """What all navigators share. Each one adds a `decide` method that returns a goal."""

    def __init__(self, qwen, history_size=3):
        self.qwen = qwen
        self.past_frames = deque(maxlen=history_size)

    def start_episode(self, target):
        """Forget everything and set what to look for, such as "cardboard box"."""
        self.target = target
        self.past_frames.clear()
        self.last_heading = None  # where the last goal pointed
        self.looks = 0
        self.seconds = 0.0

    def predict_goal(self, frame, prompt=None, current_heading=0.0, current_xy=None) -> dict:
        """One look. prompt and current_xy go unused, but some simulator versions pass them."""
        start = time.time()
        goal = self.decide([*self.past_frames, frame], current_heading)
        self.past_frames.append(frame)
        self.last_heading = goal["heading"]
        self.looks += 1
        self.seconds += time.time() - start
        return goal

    def ask(self, frames, prompt, read, times=SAMPLES, **blanks):
        """Ask the same question a few times and return the answers that could be read."""
        question = prompt.format(target=self.target, n_past=len(frames) - 1, **blanks)
        texts = [self.qwen.ask(frames, question) for _ in range(times)]
        print("Qwen:", texts)
        return [answer for answer in map(read, texts) if answer is not None]

    def steer(self, turn, blocked, heading):
        """Walk toward the target, slower on a turn when something is in the way."""
        speed = WALK_SPEED - SLOWDOWN * abs(turn) if blocked else WALK_SPEED
        if turn == 0 and self.last_heading is not None:
            # Straight ahead means where the last goal pointed, not where the robot has drifted to.
            return walk_goal(speed, self.last_heading, 0.0)
        return walk_goal(speed, heading + angle_for(turn), angle_for(turn))


class OnePrompt(Navigator):
    """`huggingface`: one question covers everything. `history_single` adds the last few frames.

    Both stop when the target is out of view.
    """

    def decide(self, frames, heading):
        prompt = prompts.EVERYTHING if len(frames) == 1 else prompts.EVERYTHING_HISTORY
        answers = self.ask(frames, prompt, replies.read_everything)
        if not replies.majority(answers, "visible"):
            return stop_goal(heading, "target out of view")
        # The first answer can also stop the robot on its own.
        if replies.majority(answers, "close") or answers[0]["close"]:
            return stop_goal(heading, "target close")
        turn = replies.middle_turn([answer["turn"] for answer in answers])
        return self.steer(turn, replies.majority(answers, "blocked"), heading)


class ThreePrompts(Navigator):
    """`twopass`: ask what is in view, then which way to turn, then whether to stop.

    `history` adds the last few frames to the first and last question. Both stop when the target is
    out of view.
    """

    def __init__(self, qwen, discrete_heading=False, direct_stop=False, **options):
        super().__init__(qwen, **options)
        self.discrete_heading = discrete_heading  # ask for the turn as a word, not a number
        self.direct_stop = direct_stop  # ask whether to stop, not where the target is

    def decide(self, frames, heading):
        visible, blocked = self.ask_scene(frames)
        if not visible:
            return stop_goal(heading, "target out of view")
        return self.approach(frames, blocked, heading)

    def approach(self, frames, blocked, heading):
        """The target is in view: turn toward it, or stop if it's close and the way is clear."""
        turn = self.ask_turn(frames[-1], blocked)
        if not blocked and self.ask_stop(frames):
            return stop_goal(heading, "target close")
        return self.steer(turn, blocked, heading)

    def ask_scene(self, frames):
        """Is the target visible, and is something in the way?"""
        prompt = prompts.SCENE if len(frames) == 1 else prompts.SCENE_HISTORY
        answers = self.ask(frames, prompt, replies.read_scene)
        return replies.majority(answers, "visible"), replies.majority(answers, "blocked")

    def ask_turn(self, frame, blocked):
        prompt, read = prompts.TURN, replies.read_turn
        if self.discrete_heading:
            prompt, read = prompts.TURN_WORD, replies.read_walk_word
        turns = self.ask([frame], prompt, read, path="blocked" if blocked else "clear")
        return replies.middle_turn(turns)

    def ask_stop(self, frames):
        alone = len(frames) == 1
        if self.direct_stop:
            prompt = prompts.STOP if alone else prompts.STOP_HISTORY
            votes = self.ask(frames, prompt, replies.read_stop)
        else:
            prompt = prompts.BOX if alone else prompts.BOX_HISTORY
            votes = self.ask(frames, prompt, replies.read_close)
        return sum(votes) > SAMPLES / 2  # a reply that can't be read is a vote to keep walking


class FrameSearch(ThreePrompts):
    """`search`: like `twopass`, but when the target is out of view, search from recent frames.

    The turns add up from where the search began, to at most half a circle either way. Unlike for
    `history`, history_size counts the current frame too.
    """

    def __init__(self, qwen, history_size=4, max_search_steps=30, **options):
        super().__init__(qwen, history_size=0, **options)
        self.max_search_steps = max_search_steps
        self.search_frames = deque(maxlen=history_size)

    def start_episode(self, target):
        super().start_episode(target)
        self.search_steps = 0

    def decide(self, frames, heading):
        visible, blocked = self.ask_scene(frames)
        if visible:
            self.search_steps = 0
            return self.approach(frames, blocked, heading)

        self.search_steps += 1
        if self.search_steps > self.max_search_steps:
            return stop_goal(heading, "searched too long")
        if self.search_steps == 1:
            self.search_frames.clear()
            self.search_start, self.turned = heading, 0.0
        self.search_frames.append(frames[-1])
        shown = list(self.search_frames)
        turns = self.ask(shown, prompts.SEARCH_FRAMES, replies.read_search_word, times=1)
        turn = turns[0] if turns else 0  # straight ahead if the reply can't be read
        self.turned = np.clip(self.turned + angle_for(turn), -np.pi, np.pi)
        new_heading = self.search_start + self.turned
        return walk_goal(SEARCH_SPEED, new_heading, new_heading - heading)


class NoteSearch(ThreePrompts):
    """`search_structured`: like `twopass`, but when the target is out of view, search from notes.

    The notes say which ways the robot has faced, and which way it faced when it last saw the
    target. If it faces that way again and the target isn't there, the last-seen note is crossed
    out. invalidation=False keeps it, and memoryless=True tells Qwen that the notes are empty.
    """

    def __init__(self, qwen, max_search_steps=30, memoryless=False, invalidation=True, **options):
        super().__init__(qwen, history_size=0, **options)
        self.max_search_steps = max_search_steps
        self.memoryless = memoryless
        self.invalidation = invalidation

    def start_episode(self, target):
        super().start_episode(target)
        self.search_steps = 0
        self.explored_bins = set()  # ways the robot has faced, counted in NOTE_STEPs
        self.last_seen_bearing = None  # the way the robot faced when it last saw the target

    def decide(self, frames, heading):
        self.explored_bins.add(round(wrap(heading) / NOTE_STEP))
        visible, blocked = self.ask_scene(frames)
        if visible:
            self.search_steps = 0
            self.last_seen_bearing = heading
            return self.approach(frames, blocked, heading)

        if self.invalidation and self.last_seen_bearing is not None:
            if abs(wrap(heading - self.last_seen_bearing)) <= SAME_WAY:
                print("The target is gone from where it was last seen, crossing that note out")
                self.last_seen_bearing = None

        self.search_steps += 1
        if self.search_steps > self.max_search_steps:
            return stop_goal(heading, "searched too long")
        notes = self.notes(heading)
        print("Notes:", notes)
        turns = self.ask(frames, prompts.SEARCH_NOTES, replies.read_turn, **notes)
        change = angle_for(replies.middle_turn(turns))
        return walk_goal(SEARCH_SPEED, heading + change, change)

    def notes(self, heading):
        """The notes in words, as directions from the way the robot faces now."""
        explored, last_seen = "none yet", "never seen yet"
        if not self.memoryless:
            angles = [wrap(index * NOTE_STEP - heading) for index in self.explored_bins]
            nearest_first = sorted((abs(angle), in_words(angle)) for angle in angles)
            # Steps 6 and -6 are the same way, so repeats are dropped.
            explored = ", ".join(dict.fromkeys(words for _, words in nearest_first))
            if self.last_seen_bearing is not None:
                last_seen = in_words(wrap(self.last_seen_bearing - heading))
        return {"explored": explored, "last_seen": last_seen}


def wrap(angle):
    """The same angle, between -pi and pi."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def in_words(angle):
    """An angle from straight ahead, in words."""
    if abs(angle) < NOTE_STEP / 2:
        return "straight ahead"
    if abs(angle) > np.pi - NOTE_STEP / 2:
        return "directly behind"
    return f"{abs(np.degrees(angle)):.0f} deg {'left' if angle > 0 else 'right'}"

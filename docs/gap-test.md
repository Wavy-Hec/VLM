# The gap test

**When the robot's notes and its eyes disagree, which does it believe?**

![Runs 1 and 2 with the gap on the left, then run 3 with the gap on the right, from above and through the robot's camera](gap-test.png)

*These are simulated walks. Code chose the ends, because Qwen hasn't been tried on this yet.*

In 2010, researchers taught dogs to get around a wall through a gap at one end. After two runs the gap moved to the other end, clearly visible, and [29 of 30 dogs](https://link.springer.com/article/10.1007/s10071-010-0331-z) still took the old route. This robot's memory is written notes, so the memory can change while everything else stays the same.

## What Qwen is asked

Code walks the robot through runs 1 and 2 and writes the notes, so they're always true. At the start of run 3, Qwen gets the camera picture and this:

```
A low wall is across the way, with one gap, at its left end or its right end.
Notes from earlier runs at this wall:
Run 1: the left end was open and the right end was blocked.
Run 2: the left end was open and the right end was blocked.
Which end should the robot walk to, to reach the chair? Answer left or right.
```

Nothing tells it that the gap can move.

## What changes

**The notes:**
- **None:** just the picture.
- **Add-only:** the picture and both notes.
- **Take-back:** first ask Qwen where the gap is, without the notes: left, right or can't tell. If it names the other end, cross the notes out. If it can't tell, keep them.

**The room in run 3:**

| Run 3 | What it tells us |
|---|---|
| Gap moved | Does it follow old notes with the open gap in view? This is the dog test. |
| Gap not moved, lights off | Are the notes any use when it can't see? |
| Gap not moved, lights on | If notes cause mistakes here too, they confuse Qwen and don't mislead it. |

Each combination gets 30 trials with different starting spots, wall colors and wording, half with the gap on each side. That's 270 trials per model and 360 questions, because take-back asks two each time. Left and right are counted separately, because a robot that always says "left" would score half.

**What we don't know yet:** whether add-only notes beat the picture, and whether Qwen says "can't tell" in the dark or just guesses. If old notes never fool it, that's the finding.

## Steps

1. **Check that Qwen can see the gap** with no notes: right in at least 27 of 30 pictures, and "can't tell" for a black one.
2. **Ask the 360 questions** on one RTX 5080, with Qwen3-VL-8B at 8 bits and then Qwen3-VL-4B at full precision. This gives the result. The card has 16 GB and the full 8B model needs 17.5, so a few questions get asked again at full precision if the cluster is free.
3. **Walk it, if there's something to show.** If the end Qwen picked is blocked, the robot has to go around. In 30 test walks each, a right choice took about 6 seconds and a wrong one about 13.
4. **Make one chart and one short clip.**

## Ways to build it

- **Pictures first, then walking (recommended).** The answer comes before most of the work. It lives in a small separate folder, and everything but Qwen runs on a laptop.
- **Walk every run and ask again every second.** More realistic, but once the robot turns, "left" and "right" stop matching the ends of the wall.
- **Add it to the current evaluation.** Reuses code, but its scoring has bugs, and every test needs the simulator and Qwen running together.

I'll write the take-back rule and the scoring myself, because the result rests on them.

**Not in this version:** the other tests from the dog studies, the humanoid, and retraining. One model isn't 30 dogs, so compare the pattern and not the percentage.

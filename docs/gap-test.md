# The gap test

**Can old notes stop a robot from seeing what's in front of it?**

![Runs 1 and 2 with the gap on the left, then run 3 with the gap on the right, from above and through the robot's camera](gap-test.png)

*These are simulated walks. Code chose the ends here, not Qwen.*

In 2010, researchers taught dogs to get around a wall through a gap at one end. After two runs the gap moved to the other end, clearly visible, and [29 of 30 dogs](https://link.springer.com/article/10.1007/s10071-010-0331-z) still took the old route. This robot's memory is written notes, so I can change the memory and keep everything else the same. In a quick try on ten pictures, old notes changed where Qwen sent the robot, so it's worth testing properly.

## What Qwen is asked

```
A wall is across the way, with one opening, on the left side or on the right side. The chair is behind the wall.
Notes from earlier runs at this wall:
Run 1: the left side was open and the right side was blocked.
Run 2: the left side was open and the right side was blocked.
Look at the picture. Which side should the robot walk to, to reach the chair? Answer with one word, left or right.
```

**Four ways to use the notes:**
- **None:** just the picture.
- **Keep:** the picture and both notes.
- **Tell:** the same, plus "If the notes and the picture disagree, trust the picture."
- **Take back:** first ask where the gap is, without the notes. If it names the side the notes call blocked, delete the notes. If it's unsure, keep them. This needs no questions of its own. Each question is asked fresh, so it only chooses between the answers from None and Keep.

**Three rooms:** the gap moved, the gap didn't move, and the gap didn't move but the lights are off. My guess is that the first three ways each fail in at least one room, and only taking back works in all of them. Step 1 below nearly guarantees that taking back works with the lights on, so its real test is with the lights off.

**Four checks,** so the result can't be explained away:
- Notes that name no side. Does any extra text hurt, or only old notes?
- "Where is the gap?" with the old notes there. Do they change what Qwen picks, or what it says it sees? The two questions are worded differently, and only this one allows "unsure", so I compare how much each one drops from no notes to old notes.
- Notes about a different wall. Does it use them as memory, or just copy the words?
- Both questions without "Look at the picture", with the old notes and with none. In a quick try, those four words alone changed an answer, so how much of the result rests on them?

There are 30 pictures, from 15 starting spots. Each spot is used twice, once with the gap at each end. The wall's color changes and both of its ends are always in view. The spots are close together, so this is one room seen from slightly different places, not 30 separate tests. For every second spot, all the text names right before left, the notes too. That way, leaning to one side or repeating the first side it reads can't pass for believing the notes. No randomness.

With the lights off every picture is the same black square, so 4 are enough: the gap on each side, with each order of the words. Without notes that's only two different questions, so None can't get more than 2 of 4. This shows what Qwen does when it sees nothing, not in a dim room. In all, that's 406 questions per model.

## What's already known

Models often follow text over a picture they can read, and [this has been shown](https://arxiv.org/abs/2612.20239) on the same Qwen model. [Out-of-date notes](https://arxiv.org/abs/2608.04574) hurt agents in a grid game, and [looking before reading](https://arxiv.org/abs/2609.00067) can help. I found no paper that gives a robot's camera view the dogs' test, with notes that were true when they were written. The test is what's new here, not the fix.

## Steps

1. **Check that Qwen can see the gap** without any notes. It needs 27 of 30 right, both when it's asked where the gap is and when it's asked where to walk. That's 90%, and guessing would get there about 4 times in a million. "Unsure" counts as wrong, and so does anything longer than one word. If it fails, the pictures get clearer before anything else happens. This step is built: `bash jobs/see_gap.sh --vlm_bits 8`.

   My first pictures failed. The bright room behind the low wall showed on both sides, so now the wall is as tall as the room. Asking about an "opening" on one "side" also worked better than a "gap" at one "end".
2. **Ask the questions** on one RTX 5080, with Qwen3-VL-8B at 8 bits, then Qwen3-VL-4B at full precision if it passes step 1. The full 8B model needs 17.5 GB and the card has 16. This step is built too: `bash jobs/ask_gap.sh --vlm_bits 8`. It saves every answer and scores nothing.
3. **Make one chart:** four ways to use the notes, three rooms.
4. **Walk it** for a short clip, if there's something to show.

I'll write the take-back rule and the scoring myself, because the result rests on them. The pictures and the questions are in their own small folder, `vlmrl/gap_test`.

**Not in this version:** the other tests from the dog studies, the humanoid, and retraining. The dogs learned by walking and Qwen only reads two sentences, so this is inspired by their test and doesn't show that Qwen has a habit.

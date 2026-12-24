# Drawer task

*Design. Nothing is built yet.*

![The scene, look 1 and look 2](drawer-task.jpg)

*From a quick test: the scene, then the wrist camera looking straight down and tilted.*

**The question.** A robot goes back to where it left something and doesn't find it. Should it delete that memory? That's right if the object is no longer in that drawer, and wrong if the robot just missed it. We want to know which rule works best, and whether a gripper adds anything the camera can't.

**What's new.** Others showed that old memory should be corrected ([EvoNav-Bench](https://arxiv.org/abs/2609.08292)), and that deleting after one failed look can backfire ([EvolvingNav](https://arxiv.org/abs/2609.39166)). The closest comparison of rules, [O-STaR](https://arxiv.org/abs/2611.39028), assumed a camera that misses 5% of the time. In our quick tests the VLM missed about 30% in tidy drawers and about half in full ones. We found no paper that tests rates like those, or adds touch.

**One trial**

1. An object lies in one of three drawers. The arm grips it once and notes the drawer, the spot, the angle, and how wide it felt.
2. While the robot is away, the object **stays**, is **nudged** to another spot in the drawer, is **taken** to another drawer, or is **swapped** (taken, with something else put in its place).
3. The arm opens the drawer and checks three ways: look 1 (straight down), look 2 (tilted), and feel (closing the gripper where the note says). The VLM answers for each picture.
4. We save one row: what really happened, and what each check said.

A nudged object still counts as there, because the note names the right drawer.

**Rules we compare.** Every trial records all three checks, so each rule is a few lines that read the same table.

| Rule | Deletes the note when |
|---|---|
| Keep | never |
| Delete | look 1 says no (what our Go2 code does now) |
| Look twice | both looks say no |
| Look and feel | look 1 says no, and the gripper doesn't feel the right width |
| Camera score | the chance that it's gone, worked out from both looks, passes 50% |
| Full score | the same, with touch added |
| Ask the VLM | the VLM says so, given the same facts as text |

The gap between the two scores is exactly what the gripper adds.

**What we get.** One figure: how often each rule is wrong as objects leave the drawer more often, split into notes wrongly deleted and notes wrongly kept. Next to it, the time each rule spends checking, since more checks should mean fewer mistakes.

**First test: does the gripper stay?** 400 trials in full drawers: 150 stayed, 50 nudged, 100 taken, 100 swapped. The gripper stays only if the full score makes at least a quarter fewer mistakes than the camera score when objects are gone 30% of the time. It also goes if the camera score is already wrong less than 5% of the time.

**Order of work.** The scene, the arm, the looks on kimq, the first test, then the full run (2,000 trials, about 2 hours on one GPU). You read each piece and explain it back before the next one starts.

**Limits.** It's simulation only, which is fine for the workshops but may not be for IROS or ICCV. Someone will say the scores are just textbook probability, and they nearly are. What we add is how often the checks really fail, and when a simple rule is good enough. The topic also moves fast, so we search again before submitting.

**To decide with your advisor**

1. Does this replace the Go2 study, or sit next to it?
2. Which deadline: the ICLR workshops (Feb 1), IROS (Mar 1) or ICCV (Mar 11)?

---

## Notes for building

**Code.** About 400 lines in `vlmrl/drawers/`, plus one job script for kimq.

- `scene.py`: the arm, drawers and objects
- `arm.py`: open, close, look, feel
- `record.py`: runs trials, asks the VLM, saves `trials.csv` and the pictures
- `rules.py`: the rules and the figure

It runs in the current `vlm` environment with MuJoCo 3.2.7. The arm comes from the `mujoco-menagerie` package (tested with 2026.12.10). It downloads the arm on first use, so run it once on the login node.

**Objects.** 20 scanned household items from [mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects) (CC BY 4.0). A short script fetches them once at commit `6ff8d275ce`, so they stay out of the repo. The VLM's misses depend on the object, so with only a few the result would be about those few.

**Rules for the code**

- Plain functions. No config files, and no class unless something has to hold state.
- Nothing catches an error and carries on.
- Every number has a name and a unit.
- The VLM gives the same answer to the same picture every time (no random sampling).
- No live servers.

**Rules for the data**

- Only the drawer in the note is opened.
- "Nudged" means moved at least 5 cm.
- If the arm doesn't get a firm hold in step 1, there's no note, so the trial is skipped and counted.
- An unclear VLM answer is never guessed. The trial is skipped and counted. If that happens in more than 1 in 100, we fix the question first.
- Touch says "still here" if the finger gap is within 5 mm of the note.
- A score is a table with one row for each mix of yes and no from its checks (4 rows for the camera, 8 with touch). It counts how often each mix shows up when the object is there and when it's gone. That way it never assumes the checks fail independently.
- It learns that table on half the trials and is judged on the other half, then the halves swap.
- Time is the simulated arm time plus the measured VLM time.
- The full run has 250 trials of each of the four cases, in tidy drawers (only the object) and full ones (three more objects).
- The figure goes from 0 to 60% gone. It counts 3 stayed for every 1 nudged, and as many taken as swapped. That mix is a guess, and changing it is one line.
- Each line in the figure gets a 95% range, worked out by resampling objects, not trials.
- The scores are also run with half and double the true rate of objects leaving, because a real robot has to guess it.

**A check to do by hand.** Say look 1 misses an object that's there a fraction *f* of the time, and wrongly sees one that's gone a fraction *q* of the time. Then deleting after one look only beats keeping when objects are gone more than *f / (1 + f − q)* of the time. Put in the rates from the full run. If the figure disagrees, the code or the maths is wrong. At the quick-test rates it comes to 22% in tidy drawers and 36% in full ones.

**From the quick tests**

- A compressed copy of the VLM missed 4 of 14 objects in tidy drawers and 5 of 9 in full ones, and never saw one that wasn't there. A second angle found 4 of 4 misses in tidy drawers and 2 of 4 in full ones. The full model has to be measured again.
- Asked to keep or delete, the VLM changed its answer in 6 of 8 cases when we swapped the order of the options. Asked what it sees, it gave the same answer both ways on 6 of 6 pictures.
- In full drawers, touch said "still here" in 18 of 20 trials where the object stayed, 4 of 20 where it was nudged, 0 of 20 where it was taken and 3 of 18 where it was swapped. The arm got a firm hold in 156 of 160 tries.
- On paper, that would cut mistakes by about half when objects are gone 30% of the time, but only if touch and the camera miss different objects. The first test checks that.
- Of 80 items we tried, 11 grip reliably: toy rhino, lion, bull, dog, train and school bus, panda figure, pink dog toy, pill bottle, white bottle and lipstick box. The library has 1,030, so 20 is realistic. Mugs and bowls are too wide.
- Drawers are 26 × 30 cm with walls about 4.5 cm high, and slide out 31 cm. Any less and the hand hits the cabinet lid.
- The stock gripper is too weak to pull a drawer, so its spring goes from 100 to 2,000 N/m.
- The arm needs 0.4 s to settle before it grips.

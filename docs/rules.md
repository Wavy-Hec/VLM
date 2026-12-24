# The rules

Every rule and number between the robot dog's camera picture and its final score. One step is 0.01 seconds. The humanoid's rules are at the top of `vlmrl/vlm/evaluate_g1.py`.

## One look

Every 10 steps (`--vlm_update_freq`) the simulator stops and waits while Qwen looks at the camera picture, 336 by 336 pixels, and answers:

1. **Can you see the target, and is something in the way?** Majority of three answers. A tie counts as no.
2. **Which way should I turn?** A number from -1 (left) to 1 (right), where 1 means 45 degrees. Median of three. Below 0.1 counts as straight on, and the robot keeps the heading it was last given.
3. **Where is the target in the picture?** Skipped if something is in the way. The robot stops if two of three answers put the bottom of the target in the lowest fifth of the picture.

It walks at 1 m/s. With something in the way it slows down the more it turns, to 0.35 m/s at the sharpest.

Answers that can't be read are thrown out. With none left, question 1 counts as not seeing the target, question 2 as straight on, and question 3 as don't stop.

Qwen's answers vary (temperature 1, top-p 0.95, top-k 20), which is why most questions are asked three times. The walking policy's moves vary too, unless you pass `--deterministic` as the job script does.

The versions differ in how they ask:

- `huggingface` and `history_single` ask everything in one question. They stop if no answer can be read, they check for stopping even with something in the way, and the first readable answer can stop the robot on its own.
- `history` and `history_single` also show the 4 pictures before the current one (`--history_size`). In `history`, question 2 still gets only the current picture.
- The others have two options. `--discrete_heading` asks for one of five words instead of a number: left and right count as 0.5, the slight ones as 0.15. `--direct_stop` asks whether to stop, not where the target is.

## When it can't see the target

`huggingface`, `twopass`, `history` and `history_single` stop.

`search` and `search_structured` keep walking at 0.3 m/s and turn the way Qwen says. After 30 looks in a row without the target (`--max_search_steps`) they stop too.

- `search` shows Qwen the last 4 pictures, counting the current one (`--history_size`), and asks once for one of five turns: 13.5 degrees, 4.5 degrees or none, to either side. The turns add up to half a circle at most. It forgets the pictures once it sees the target again.
- `search_structured` puts its notes in the question and takes a turn of up to 45 degrees, median of three. Here straight on means the way the robot is facing now.

The notes hold two things:

- **Directions already explored.** Every direction the robot faced during a look, in steps of 30 degrees. The current one counts, so Qwen always reads that straight ahead is explored. Nothing comes off this list during a run.
- **Last seen toward.** The way the robot was facing when it last saw the target, which can be up to 45 degrees off from where the target was.

There's also a line for landmarks, which always says none.

If the robot faces within 25 degrees of the last-seen direction and can't see the target, that note is crossed out. This can happen on the very next look, when the target has only just left the picture. `--no_invalidation` turns crossing out off, and `--memoryless` leaves both notes blank.

## When a run ends

- After `--n_steps` steps: 500, or 1000 with the job script.
- When the robot's average speed over the last 100 steps is under 0.1 m/s. Stopping doesn't end the run by itself. The robot stands still until its next look and can start walking again.
- When its body drops below 0.25 m, only 2 cm lower than it starts. That isn't always a fall. Turning the same way for about a second can be enough. The simulator puts the robot back at the start before measuring, so the score is for the start and not for where it got to.

## The score

The simulator decides this, using the first line that fits:

| Result | When |
|---|---|
| FAILURE | The front of the robot's body touched something, the target included |
| SUCCESS | It ended within 1 m of the target (`--success_distance`) |
| PARTIAL | It ended within 5 m, which is where 30 of the 60 scenes start |
| FAILURE | It ended farther away |

Distance is measured along the floor, from the middle of the robot to the middle of the target. If the code crashes in a scene, `results.json` says ERROR and the run goes on.

Only two kinds of touch exist in this simulation: the feet on the floor, and a ball 30 cm wide at the front of the body against the things in the room. The legs, sides and back go straight through furniture, and that isn't counted.

The simulator has a PARTIAL for touching the target, but it looks for the target's shapes on the wrong body and never finds them. `--success_velocity` is passed on, but the simulator ignores it.

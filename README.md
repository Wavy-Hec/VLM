# VLM navigation

A vision-language model tells a robot dog where to walk, using only the robot's camera. It runs in MuJoCo with a Unitree Go2. The G1 humanoid is in here too, but it can't steer yet and only walks straight ahead.

<img src="docs/go2-camera.gif" width="480" alt="View from the Go2's camera as it walks past a couch and up to a chair">

*What the Go2's camera sees as it walks to a chair. In this clip the direction comes from the simulator, not the VLM.*

There are two parts. Every few steps, Qwen3-VL looks at the camera image and answers a few questions: can it see the target, is something in the way, which way should it turn, and is it close enough to stop. The code turns the answers into a speed and a heading. A walking policy trained with PPO takes those and moves the legs. Neither one is trained on the other.

This started as our ICMLA 2026 paper, [Vision-Language Guided Quadruped Navigation with Reinforcement Learning Control](https://wavy-hec.github.io/PortfolioWebsite/papers/lugo-icmla-2026.pdf). In the paper the target is in view at the start, and the robot stops if it loses sight of it. In this repo I'm working on what comes next: searching for something the robot can't see yet, and what happens when its memory is wrong. The Qwen model, how often it looks and what counts as success have all changed since the paper, so the numbers don't compare.

## The question

Can old notes stop a robot from seeing what's in front of it?

Real dogs have been tested on something like this. In [one study](https://link.springer.com/article/10.1007/s10071-010-0331-z) they learned to get around a wall through a gap at one end. Then the gap moved to the other end, in plain sight, and 29 of 30 dogs still took the old way. I want to give the robot the same test. Its memory is written notes, so I can change the notes and keep everything else the same.

The plan is one page: [docs/gap-test.md](docs/gap-test.md). Steps 1 and 2 are built: checking that Qwen can see the gap without any notes, and asking it all the questions, with notes and without. The scoring comes next.

## What the robot remembers

Every version uses the same camera and walking policy. The questions and the memory change, and a few rules with them. For example, `search` makes smaller turns than `search_structured`. You pick one with `--predictor`.

| `--predictor` | What it remembers | If it can't see the target |
|---|---|---|
| `huggingface` (default) | Nothing. Asks everything in one question | Stops |
| `twopass` | Nothing. Asks about seeing, steering and stopping separately | Stops |
| `history_single` | The last few frames, otherwise like `huggingface` | Stops |
| `history` | The last few frames, otherwise like `twopass` | Stops |
| `search` | The last few frames without the target | Looks around |
| `search_structured` | Written notes on where it has looked and where it last saw the target | Looks around |

`search_structured` can take a note back. If the robot faces where it last saw the target and it isn't there, that note gets crossed out. `--no_invalidation` turns that off and `--memoryless` keeps the notes blank. Those three differ only in the notes, so they can be compared.

[docs/rules.md](docs/rules.md) has every rule and number: how the robot turns, when it stops and how a run is scored.

## Setup

**On your own computer** you need an NVIDIA GPU with 16 GB, and Linux or Ubuntu inside Windows (WSL). One command installs everything into `.venv`:

```bash
bash setup.sh
```

**On our cluster**, use conda. The versions are the same.

```bash
conda env create -f environment.yml
```

Qwen3-VL-8B-Instruct downloads from Hugging Face the first time you run it (17.5 GB). [docs/simulator.md](docs/simulator.md) covers the simulator, the setup problems I ran into and the parts that aren't public.

## Running

The same scripts run in both places, from the top folder of the repo: `bash` on your own computer, `sbatch` on the cluster. Anything after the script's name is passed on to the Python program.

```bash
# one scene, with written notes, on a 16 GB GPU
bash jobs/evaluate.sh --vlm_bits 8 --predictor search_structured --scenarios chair_01

# steps 1 and 2 of the gap test, on a 16 GB GPU
bash jobs/see_gap.sh --vlm_bits 8
bash jobs/ask_gap.sh --vlm_bits 8

# every scene, on the cluster
sbatch jobs/evaluate.sh --predictor history --history_size 3
```

Each evaluation saves a video of every scene and a `results.json` to `outputs/evaluate_<date>_<time>`. The gap test saves its pictures and answers to `outputs/gap_test`. On the cluster, logs go to `logs/`.

At full precision Qwen3-VL-8B needs 17.5 GB. `--vlm_bits 8` squeezes it to about 10 GB, and `--vlm_model Qwen/Qwen3-VL-4B-Instruct` fits without squeezing. Either one can change Qwen's answers, so only compare runs with the same settings. `results.json` records them.

Training a walking policy (`jobs/train.sh`) still needs the cluster, but the trained Go2 policy is already in `models/`. The cluster scripts ask for the `kimq` partition, and for two GPUs when Qwen and the simulator run together, one for each.

The tests run without a GPU or the simulator:

```bash
pytest
```

## Code

In the order I'd read it:

```
vlmrl/vlm/prompts.py        what Qwen is asked
vlmrl/vlm/navigators.py     what the robot does with the answers, and what it remembers
vlmrl/vlm/replies.py        reading Qwen's answers
vlmrl/vlm/qwen.py           running the model
vlmrl/vlm/evaluate.py       runs the Go2 through the scenes
vlmrl/vlm/evaluate_g1.py    walks the G1 straight ahead and checks whether it gets there
vlmrl/gap_test/pictures.py  the gap test's 30 pictures
vlmrl/gap_test/questions.py what Qwen reads: the room, the notes and the question
vlmrl/gap_test/ask.py       step 2 of the gap test: ask everything and save the answers
vlmrl/gap_test/see.py       step 1 of the gap test: can Qwen see the gap?
vlmrl/scenes.py             finding and loading scenes
vlmrl/rl/                   training and checking the walking policies
jobs/                       scripts that run all this, on the cluster or your own computer
setup.sh                    one-time setup on your own computer
models/                     the trained Go2 policy, from older settings than go2.yaml
```

The simulator is [our fork](https://github.com/jerwng/loco-mujoco) of [loco-mujoco](https://github.com/robfiras/loco-mujoco).

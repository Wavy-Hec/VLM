# VLM navigation

A vision-language model tells a robot dog where to walk, using only the robot's camera. It runs in MuJoCo with a Unitree Go2, and there's support for the G1 humanoid too.

<img src="docs/go2-camera.gif" width="480" alt="View from the Go2's camera as it walks past a couch and up to a chair">

*What the Go2's camera sees as it walks to a chair. In this clip the direction comes from the simulator, not the VLM.*

There are two parts. A walking policy trained with PPO takes a speed and a heading and moves the legs. Every few steps, Qwen3-VL looks at the camera image and picks the next speed and heading. Neither one is trained on the other.

This started as our ICMLA 2026 paper, [Vision-Language Guided Quadruped Navigation with Reinforcement Learning Control](https://wavy-hec.github.io/PortfolioWebsite/papers/lugo-icmla-2026.pdf). In the paper the target is in view at the start, and the robot stops if it loses sight of it. In this repo I'm working on what comes next, which is searching for something the robot can't see yet.

## Memory

To search, the robot has to remember where it has looked. The question I'm testing is what happens when that memory is wrong, for example because someone moved the chair. My guess is that a memory that only adds things will hurt once the room changes, and that the robot needs to be able to take things back.

The versions below use the same camera, walking policy and commands. Only the memory changes. You pick one with `--predictor`.

| `--predictor` | What it remembers |
|---|---|
| `twopass` | Nothing. It stops if the target isn't in view |
| `search` | The last few camera frames |
| `history`, `history_single` | The last few frames, on some of the passes |
| `search_structured` | A written list of where it has looked and where it last saw the target |

`search_structured` is the new one. If the robot turns back to where it thinks the target is and it isn't there, that entry gets removed. `--no_invalidation` turns that off and `--memoryless` empties the list, so the two can be compared.

## Setup

```bash
conda env create -f environment.yml
conda activate vlm
```

Qwen3-VL-8B-Instruct downloads from Hugging Face the first time you run it.

## Running

Everything runs as a SLURM job:

```bash
# train the Go2 to walk
sbatch job_scripts_rl/train_go2.sh

# one search in the kitchen scene, starting with the target out of view
sbatch job_scripts_vlm/inference_vlm_kitchen_search_structured.sh

# all the scenarios
sbatch job_scripts_vlm/run_vlm_sweep.sh
```

Each run saves a video and a `results.json` to `--output_dir`.

## Code

```
vlmrl/rl/           training and checking the walking policies
vlmrl/vlm/          the VLM navigator, evaluation and LoRA fine-tuning
vlmrl/utils/        scenes, bounding boxes and plots
job_scripts_rl/     SLURM scripts for training
job_scripts_vlm/    SLURM scripts for the navigator
models/             the trained Go2 policy
docs/               design notes and setup problems I ran into
```

The simulator is [our fork](https://github.com/jerwng/loco-mujoco) of [loco-mujoco](https://github.com/robfiras/loco-mujoco).

## Where it's at

The walking policy, all the navigators above and the visibility logging work. I still need the script that scores the runs and more scenes that start with the target out of view. After that come scenes where the furniture moves. The full plan is in [docs/task_spec.md](docs/task_spec.md) and [docs/EVAL_SPEC.md](docs/EVAL_SPEC.md).

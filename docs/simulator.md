# The simulator

The robots, the scenes and the loop that runs an evaluation come from [our fork](https://github.com/jerwng/loco-mujoco) of [loco-mujoco](https://github.com/robfiras/loco-mujoco). `setup.sh` and `environment.yml` both install it. The version on PyPI won't work, because it has none of the parts below.

## What the fork adds

- **A camera on the robot.** `egocentric_cam` on the Go2 and the H1. Pass `default_camera_mode="ego_head"` when making an environment to record from it. On the Go2 it sees 90 degrees.
- **A way to hide markers.** `show_visual_geoms=False` leaves out what loco-mujoco draws over the scene, like the goal arrow and the reference motion. `evaluate.py` uses it, because with some seeds the tip of the arrow was in Qwen's picture.
- **60 scenes for the Go2**, in `loco_mujoco/models/unitree_go2/scenarios`. Ten each for a chair, couch, bookshelf, table, cardboard box and trash can. The target is in view at the start of all of them. Each folder has the scene and a `scenario.md` that names the target.
- **The evaluation loop**, `PPOJaxCollectVLMRL.play_policy`. It asks the navigator for a heading, walks the robot and scores the run. [rules.md](rules.md) has the scoring.

## What isn't public

A fresh install can't run these, because the parts they need are only in my own copy of the simulator:

- the kitchen scenes, where the target starts out of view
- the G1, which needs its scenes and its walking policy
- `check_visibility.py`, which needs the code that works out whether the target is really in view

## Setup problems

- **Python has to be 3.10.** The cluster has 3.9, so conda installs it there. `setup.sh` gets its own copy.
- **JAX has to be 0.6.0.** With 0.6.2, every reward is 0 and the policy's actions are `nan`.
- **Leave JAX's compile cache off** (`JAX_COMPILATION_CACHE_DIR`). On a CPU, a second run that loaded its programs from the cache got the physics wrong and the robot barely moved. I haven't tested it on a GPU.
- **Drawing without a screen** needs `MUJOCO_GL`. `jobs/env.sh` sets it to `egl` on the cluster and to `osmesa` elsewhere, which is slower but doesn't depend on the graphics driver. OSMesa fails inside the conda environment, because conda's C++ library is too old for it.
- **Saving videos needs `ffmpeg`.** Both setups install it.
- **An editable install confuses VS Code.** If it can't find `loco_mujoco`, reinstall with `pip install -e . --config-settings editable_mode=strict`.

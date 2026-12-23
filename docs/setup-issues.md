# LocoMujoco Issues

### Running Python 3.10 on the Cluster

#### Issue
Installing `pip` packages from `loco-mujoco` repo requires Python 3.10.\*. Cluster only has Python 3.9.\* installed.

#### Solution
Install Python 3.10.* using `conda`

### Fixed OpenGL Error

#### Issue

Running `experiment.py` gives OpenGL error.

#### Solution
Install required packages using `conda` from this link: 


Use EGL rendering method

### Install ffmpeg on the Cluster

#### Issue
Running `eval.py` gives error rooted from running `ffmpeg` subprocess command

#### Solution
Install `ffmpeg` on `conda`

### Update `eval.py` to `headless` config

#### Issue
Evaluation rendering uses `GLFW` instead of `EGL`

#### Solution
Update `config.experiment.env_params["headless"]` from `False` to `True` in `eval.py`

### Update jax to 0.6.0

#### Issue
Running `experiment.py` outputs error with jax v0.6.2: 

> All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs?Working around this by using the full hints set instead.

This caused the rewards to be 0 for every timestep and `nan` actions during evaluation

#### Solution

Downgrade jax to v0.6.0

### VS Code Warning: import loco-mujoco could not be resolved

#### Issue
loco-mujoco is installed in editable mode, which is not recognized as imports by PyLance.

(https://github.com/microsoft/pylance-release/issues/3473)

#### Solution

Install loco-mujoco in **strict** editable mode.

`pip install -e . --config-settings editable_mode=strict`
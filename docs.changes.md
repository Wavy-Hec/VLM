# LocoMujoco Changes

### LocoMujoco Camera
#### Added egocentric camera to Unitree H1

- Modified the XML (`loco_mujoco/models/unitree_h1/h1.xml`) to include a `<camera>` tag under `<body name="torso_link">`
    - Same changes applied to the UnitreeGo2 robot, at `loco_mujoco/models/unitree_go2/go2.xml`

- Updated `viewer.py` (`loco-mujoco/loco_mujoco/core/visuals/viewer.py`) to have a egocentric camera mode (`ego_head`)

```
self._all_camera_modes = ("static", "follow", "top_static", "ego_head")

...

if self._camera_mode_target == "follow":
    ...
elif self._camera_mode_target == "ego_head":
    if self._camera_mode != "ego_head":
        self._camera.fixedcamid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, "egocentric_cam")
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FIXED

```

### LocoMujoco Multiple Cameras during Evaluation [NO LONGER USED]
#### Added option to override camera in mujoco_mjx.mjx_render() method
-----[NO LONGER USED]-----
- Instead, pass param `default_camera_mode` when making environment, see above (Add egocentric camera to Unitree H1)
- Modified `mjx_render` method in `mujoco_mjx.py` (`loco-mujoco/loco_mujoco/core/mujoco_mjx.py`) to accept
an optional `override_camera` parameter. 
- If passed, overrides the camera defined in the configuration using (`default_camera_mode`).

### LocoMujoco Rendering
#### Removed Mocap motions from rendering
- Added new parameter `show_visual_geoms` to `MujocoViewer` in `viewer.py`, defaults to `True`
- Show mocap motions only when `show_visual_geoms` is `True`
- Edited `MujocoViewer.render` and `MujocoViewer.parallel_render` to only add visual geoms when `show_visual_geoms` is `True`

### LocoMujoco Training & Evaluation Scripts
- Moved `yaml` configuration files into `custom_loco_mujoco/configs` folder
- Updated job scripts to pass in `--config_path` and `--config_name`
- Example for Unitree H1: `python experiment.py --config-path=/home/chenyuanwang01/VLAHum/vlahum/custom_loco_mujoco/configs \
    --config-name=h1`

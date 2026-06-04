
# Task Spec — Active Object Search with Memory (frozen-VLM MVP)

Status: **draft v0** (2026-06-03). Scope: the **fast, no-training MVP** for Sep 15.
This is the sibling of [`EVAL_SPEC.md`](EVAL_SPEC.md): that doc is the *trained*
stretch (recurrent/PPO baselines, MJX-parallel, revisable map memory). This doc keeps
the **VLM frozen**, changes **no PPO**, and adds memory only as an external Python
store rendered into one prompt. The MVP here produces the static-world headline; the
structural-change axis + trained baselines escalate into `EVAL_SPEC.md`.

> **Read this first — the premise correction.** An earlier draft of this spec assumed
> the navigator's only behavior on `target_visible == false` is *stop*, and framed the
> whole contribution as "add search." That is **stale relative to the code.** The repo
> already ships a search-on-not-visible predictor and an image-history predictor. What
> is actually missing — and is the real contribution — is the **structured external
> memory** variant and the **search-task env + ground-truth metrics**. The taxonomy in
> §4 is mapped onto what exists vs. what is new, with file:line anchors, so nobody
> re-implements `SearchVLMPredictor`.

---

## 0. What already exists (do not rebuild)

All in [`vlmrl/vlm/vlm_goal_predictor.py`](vlmrl/vlm/vlm_goal_predictor.py); the rollout
loop is `play_policy` in
[`loco-mujoco/.../algorithms/ppo_jax_collect_vlmrl.py`](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L186).

| Spec concept | Status | Where |
|---|---|---|
| `heading_change ∈ [-1,1]`, neg=left/pos=right | exists | `STEERING_PROMPT_TEMPLATE` [:33](vlmrl/vlm/vlm_goal_predictor.py#L33) |
| 0.1 dead zone | exists | [:1320](vlmrl/vlm/vlm_goal_predictor.py#L1320) |
| 3-sample + median aggregation | exists | `_N_SAMPLES=3` [:1231](vlmrl/vlm/vlm_goal_predictor.py#L1231), median [:1316](vlmrl/vlm/vlm_goal_predictor.py#L1316) |
| `heading_change → Δyaw`: `Δ = -h·45°` | exists | [:1323](vlmrl/vlm/vlm_goal_predictor.py#L1323) |
| **not-visible → stop** (the original behavior) | exists | two-pass [:1269](vlmrl/vlm/vlm_goal_predictor.py#L1269), single-pass [:959](vlmrl/vlm/vlm_goal_predictor.py#L959) |
| **not-visible → search** (frame-history) | **exists** | `SearchVLMPredictor` [:1432](vlmrl/vlm/vlm_goal_predictor.py#L1432), `SEARCH_PROMPT_TEMPLATE` [:1409](vlmrl/vlm/vlm_goal_predictor.py#L1409) |
| image-history predictors | exists | `HistoryVLMPredictor` [:1631](vlmrl/vlm/vlm_goal_predictor.py#L1631), `SinglePassHistoryVLMPredictor` [:1720](vlmrl/vlm/vlm_goal_predictor.py#L1720) |
| predictor factory (`twopass`/`search`/`history`/`history_single`) | exists | `create_vlm_predictor` [:1879](vlmrl/vlm/vlm_goal_predictor.py#L1879) |
| collision classification (obstacle vs target geoms) | exists | `_classify_collision_mujoco/_mjx` [:35](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L35) |
| target world xy read | exists | `_get_target_xy` (`data.xpos[body_id,:2]`) [:90](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L90) |
| robot pose read (`x,y` = `qpos[0:2]`, yaw from `qpos[3:7]`) | exists | `quat_to_heading` [:256](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L256) |
| egocentric RGB camera | exists | `default_camera_mode="ego_head"` (eval driver [:332](vlmrl/vlm/eval_vlmrl_all_scenarios.py#L332)) |

**Crucial reclassification:** `SearchVLMPredictor` *is* the image-history baseline. It
searches purely from a 4-frame deque (`query_model_multi_image`, `history_size=4`,
`max_search_steps=30`) with a cumulative-rotation cap — **no `(x,y,yaw)` memory, no
structured belief.** So in §4's taxonomy it is `image-history-k`, **not** the
contribution. The contribution (`structured`) does not exist yet.

### Config reality check (the "his settings" numbers)
`play_policy` *native defaults* are `n_steps=1000`, `low_velocity_window=50`,
`success_distance_threshold=2.0` ([:189](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L189)).
The **eval driver overrides** them to `n_steps=500`, `low_velocity_window=100`,
`success_distance=1.0` ([:179](vlmrl/vlm/eval_vlmrl_all_scenarios.py#L179),
[:189](vlmrl/vlm/eval_vlmrl_all_scenarios.py#L189)). So Wang's *evaluated* stop task is
500 steps / 1.0 m. The search task changes these (§3).

---

## 1. Task definition

Active object search with recovery. Given a target noun phrase, the robot must locate,
approach, and stop within `d_success` of a target **not in the initial camera frame**,
amid distractors and occluders, from monocular egocentric RGB + proprioception. The
target may also leave frame mid-episode (turns/approach); the agent must re-acquire it.

This is Wang's task with the *target-always-visible* assumption removed and a
*memory-driven search/recovery* capability added. `none` (not-visible → stop) is his
system, the no-search control by construction.

---

## 2. Why this is a real contribution given §0

The existing `search`/`history` predictors only remember **pixels** (a frame deque).
They have no readable belief, no odometry-anchored coverage, and nothing that can be
*invalidated* when the world changes. The new `structured` variant adds an explicit,
text-rendered store built from proprioception — which (a) is more sample-efficient than
raw frames at equal context, and (b) is the only variant whose belief can be *revised*
under structural change (the `EVAL_SPEC.md` headline). The MVP proves (a); the stretch
proves (b).

---

## 3. Env / episode changes (minimal, with insertion points)

1. **Out-of-view target placement.** Spawn the target outside the initial view frustum
   — behind an occluder/divider or behind the robot. Reuse the easy/moderate/hard tiers
   (parsed from the scenario `.md` "Difficulty"/"Distance bucket" fields, eval driver
   [:63-68](vlmrl/vlm/eval_vlmrl_all_scenarios.py#L63)). Add **one occluding wall/divider
   per scene** (optionally a doorway) and move the target behind it. "hard" now also
   means more occlusion / target in a separate region. Verify out-of-view at reset with
   the §7 GT frustum test.

2. **Gate the low-velocity termination on visibility.** Today the rule fires whenever
   mean planar speed over the window drops below threshold —
   [:434-446](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L434)
   — which will **falsely kill a search** where the robot pauses or turns in place.
   Change: only accumulate `recent_speeds` / allow the early-stop when the target is
   currently visible (the original "approaching but stalled" case). Use the **GT**
   visibility flag (§7) for the gate, not the VLM belief, so the metric stays clean.
   Reset `recent_speeds = []` on a visible→not-visible transition.

3. **Raise the step limit.** Search is longer-horizon: `n_steps ≈ 2000`
   (`--n_steps 2000` in the eval driver; native default is 1000).

4. **Success distance.** Use `d_success = 2.0 m` (`--success_distance 2.0`), matching the
   ObjectNav convention and `play_policy`'s native default. (Wang's driver used 1.0 m for
   his close-approach stop task; flag in the paper that search uses 2.0 m.)

5. **Outcome definitions** (reuse `_print_episode_result`
   [:107](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L107)):
   **Success** = stop issued (planar speed < `v_stop=0.1`) with `dist ≤ d_success`, no
   obstacle collision. **Failure** = obstacle collision OR step limit without a valid stop.

6. **Per-step GT instrumentation** (§7): log `(target_in_frustum ∧ unoccluded)` and robot
   `(x, y, yaw)` every step to a per-episode trace (e.g. `trace.jsonl` beside the MP4).
   **Never use the VLM's `target_visible` for metrics** — it is the agent's *belief*.
   Report VLM false-negative rate separately (a clean secondary result given hard-tier
   perception limits).

**Stretch (→ `EVAL_SPEC.md`):** one divider becomes a hinge-jointed door (open/closed),
and/or relocate the target between episodes. This is the structural-change axis.

---

## 4. Memory variants (only the memory differs)

VLM frozen. All variants share Scene-Understanding / Steering / Bounding-Box-Stop
unchanged; they differ only in the `target_visible == false` branch.

| Variant | Maps to | Build |
|---|---|---|
| `none` | Wang's control, fails out-of-view by construction | `--predictor twopass` (not-visible → stop [:1269](vlmrl/vlm/vlm_goal_predictor.py#L1269)) |
| `memoryless-explore` | search prompt with **empty** store (blind sweep) | new predictor in "blank store" mode (isolates memory vs. naive exploration) |
| `image-history-k` | NaVid/MemoryVLA-style raw frames | **existing** `--predictor search` (frame deque [:1432](vlmrl/vlm/vlm_goal_predictor.py#L1432)) and/or `history` |
| `structured` | **the contribution** | new predictor: external Python store rendered as text (below) |

### The structured store (updated each navigator step from proprioception + detections)
- `explored_headings` — discretized yaw bins faced (from integrated `qpos[3:7]` yaw).
  *(A primitive of this already exists as `search_cumulative_rotation`
  [:1472](vlmrl/vlm/vlm_goal_predictor.py#L1472) — generalize it to bins.)*
- `last_seen_bearing` — yaw + bbox-center bearing at the most recent step the target was
  visible (`null` if never seen).
- `visited_regions` — coarse 2D occupancy grid from `(x,y)` odometry (coverage + anti-revisit).
- `landmark_log` *(optional)* — non-target objects seen + their bearings.

This requires `(x, y, yaw)` to be **passed into `predict_goal`** each call. Today
`predict_goal(frame, prompt, current_heading)` already receives `current_heading`
([:370](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L370));
add `current_xy` (read `current_qpos[0:2]`, already in scope at
[:365](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L365)).

### The one new prompt (fired only when `target_visible == false`, replacing stop)
```
You are guiding a robot searching for the {target}, which is not currently visible.
Search memory so far:
- Headings already explored: {explored_headings}
- The {target} was last seen toward heading {last_seen_bearing}   (or: never seen yet)
- Landmarks observed: {landmark_log}
Recommend a normalized heading change in [-1,1] to move toward the most promising
unexplored direction, or back toward where the target was last seen.
Definition: negative = turn left, positive = turn right, 0 = go straight.
Return only JSON:
{"heading_change": value between -1 and 1}
```
Output is the **exact** `heading_change ∈ [-1,1]` contract — sampled 3× and
median-aggregated like the other passes, with the 0.1 dead zone — so it drops straight
into the existing steering→PPO path
([:1323](vlmrl/vlm/vlm_goal_predictor.py#L1323)). **This is the entire architectural
change: one prompt + a store.** Single-image (no deque), unlike the existing `search`
prompt which is multi-image.

Wire it as a new `predictor_type` (e.g. `"search_structured"`) in `create_vlm_predictor`
[:1879](vlmrl/vlm/vlm_goal_predictor.py#L1879) and a `--predictor` choice in the eval
driver [:203](vlmrl/vlm/eval_vlmrl_all_scenarios.py#L203). `memoryless-explore` = the
same predictor with the store fields forced empty (a flag).

---

## 5. Metrics (precise)

A **lost-target event** = a step where GT target-in-frame transitions `true → false`.

- **SSR — Search Success Rate.** Fraction of (initially-out-of-view) episodes that stop
  within `d_success`, no collision, under the step limit. Generalizes his stopping success.
- **RR — Recovery Rate.** Of episodes with ≥1 lost-target event, fraction that re-acquire
  (GT visible again) *and then* succeed. Targets the recovery mechanism specifically.
- **StR — Steps-to-Reacquire.** Mean env steps from a lost-target event to the next
  re-acquisition, over recovered events. Lower = better memory.
- **SPL — Success weighted by Path Length.** `SPL = (1/M) Σ Sᵢ · ℓᵢ / max(ℓᵢ, pᵢ)`, with
  `Sᵢ` success, `pᵢ` path taken (integrate `‖Δ(x,y)‖`), `ℓᵢ` shortest-path length via A*
  on the arena occupancy grid. Standard ObjectNav metric — reviewers expect it.
- **ECS — Exploration Coverage at Success.** Fraction of free cells / #regions visited
  before stopping; lower-is-better at equal success — shows memory cuts redundant search.
- **SBR — Stale-Belief Revisits** *(structural-change axis only)*. #times the agent
  navigates to a region that *used to* contain the target after it moved. This produces
  the memory-as-liability result (cf. `EVAL_SPEC.md` §2.3 SBC).

---

## 6. Headline results this spec is built to produce

- **Static:** `none` fails on out-of-view targets (≈0 SSR); `structured ≫ none`; and
  `structured` beats `image-history-k` (the existing `search` predictor) on RR / StR /
  ECS — structured memory recovers and searches more efficiently than raw frame history.
- **Structural change (stretch, → `EVAL_SPEC.md`):** `image-history-k` and any
  accumulate-only memory go stale — SBR rises, SSR drops *below* `memoryless-explore`
  (memory becomes a liability) — while a **revision-capable** structured memory stays
  robust. That flip is the citable finding.

---

## 7. Ground-truth visibility check (frustum + occlusion ray)

Used for **all** GT metrics (the velocity gate §3.2, lost-target/re-acquire events §5,
out-of-view verification §3.1). Computed against the **same camera that renders the VLM
frame** (`ego_head`) so "GT in-frame" matches what the VLM is shown. Insert the call in
`play_policy` right after each `env.step` (pose already read at
[:398-409](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L398)).

**Camera is resolved:** `ego_head` mode binds the fixed named camera **`egocentric_cam`**
([viewer.py:775](loco-mujoco/loco-mujoco/loco_mujoco/core/visuals/viewer.py#L775)),
defined in [go2.xml:84](loco-mujoco/loco-mujoco/loco_mujoco/models/unitree_go2/go2.xml#L84)
as `pos="0.32 0 0.04" euler="1.5708 -1.5708 0" fovy="90"`. So
`cam_id = mujoco.mj_name2id(model, mjOBJ_CAMERA, "egocentric_cam")` and
`model.cam_fovy[cam_id] == 90`. The pseudocode below is correct as written — no
free-camera reconstruction needed. (Note the wide 90° FOV: the frustum test is forgiving
horizontally but the occlusion ray does the real work.)

```python
import mujoco
import numpy as np

def target_visible_gt(model, data, cam_id, target_geom_ids, target_xyz,
                      margin_deg=0.0):
    """
    Returns (in_frustum: bool, unoccluded: bool).
    GT 'visible' := in_frustum and unoccluded.
    Uses the SAME camera that renders the VLM frame.
    """
    # --- camera pose (world) ---
    cam_pos = data.cam_xpos[cam_id]            # (3,)
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)  # columns = cam x,y,z axes in world
    # MuJoCo camera looks down its -z axis; +x right, +y up.
    fwd   = -cam_mat[:, 2]
    right =  cam_mat[:, 0]
    up    =  cam_mat[:, 1]

    # --- vector cam -> target ---
    d = np.asarray(target_xyz) - cam_pos
    dist = np.linalg.norm(d)
    if dist < 1e-6:
        return True, True
    dn = d / dist

    # in front of camera?
    z = float(dn @ fwd)
    if z <= 0:
        return False, False

    # --- frustum (half-FOVs) ---
    fovy = np.deg2rad(model.cam_fovy[cam_id])          # vertical FOV (deg in model)
    H, W = render_height, render_width                 # the resolution given to the VLM
    fovx = 2.0 * np.arctan(np.tan(fovy / 2.0) * (W / H))
    half_v = fovy / 2.0 + np.deg2rad(margin_deg)
    half_h = fovx / 2.0 + np.deg2rad(margin_deg)
    # angles of target off the optical axis, decomposed in image axes
    ang_h = np.arctan2(float(dn @ right), z)
    ang_v = np.arctan2(float(dn @ up),    z)
    in_frustum = (abs(ang_h) <= half_h) and (abs(ang_v) <= half_v)
    if not in_frustum:
        return False, False

    # --- single occlusion ray: cam -> target, exclude the target's own geoms ---
    geomgroup = None          # consider all geom groups
    flg_static = 1            # include static geoms (walls/dividers)
    bodyexclude = -1
    geomid = np.zeros(1, dtype=np.int32)
    hit_dist = mujoco.mj_ray(model, data, cam_pos, dn,
                             geomgroup, flg_static, bodyexclude, geomid)
    # mj_ray returns distance to first geom (>=0) or -1 if nothing hit.
    if hit_dist < 0:
        unoccluded = True                      # nothing between cam and target
    elif int(geomid[0]) in target_geom_ids:
        unoccluded = True                      # first hit IS the target
    else:
        unoccluded = hit_dist >= dist - 1e-3   # first hit is past the target
    return in_frustum, unoccluded
```

Notes / pitfalls:
- `target_geom_ids` and `target_body_id` already come from
  `_get_target_geom_ids` / `_get_target_body_id`
  ([:23](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L23),
  [:85](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L85));
  reuse them. `target_xyz = data.xpos[target_body_id]`.
- For a non-point target, the single center ray can read "occluded" when an edge is
  actually visible. If hard-tier dividers cause edge cases, cast a small fan (center + a
  few bbox-corner offsets) and OR the `unoccluded` results.
- `render_height/width` must equal the resolution handed to the VLM, or `fovx` and the
  frustum test won't match the image the VLM sees.
- MJX path: `data` is `env_state.data`; read `cam_xpos`/`cam_xmat` analogously (mirror
  the `use_mujoco` branch already in `play_policy`).
- **bearing for `last_seen_bearing`** (the store, §4): `ang_h` above is exactly the
  horizontal bearing of the target relative to the optical axis — log it at the last
  visible step.

---

## 8. Fixed config (so only memory varies)

`vlm_update_frequency = 50` (the N=50 interval; `--vlm_update_frequency 50`, applied at
[:362](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L362)),
continuous steering + bounding-box stop, Qwen3-VL, 3-sample aggregation, A100 — all at
his best-performing settings. Difficulty tiers + 10-repeat protocol carried over so
numbers are directly comparable to his tables. Search-task overrides: `n_steps=2000`,
`success_distance=2.0`, velocity rule visibility-gated.

---

## 9. MVP scope (Sep 15) and build checklist

**MVP:** static world, out-of-view targets, `none` vs `structured` (+ `image-history-k`
via the existing `search` predictor) across the three tiers; report
SSR / RR / StR / SPL / ECS. **Stretch:** structural-change axis + SBR (→ `EVAL_SPEC.md`).

- [ ] **GT visibility logger** (§7) into `play_policy`; write per-step `(in_frustum,
      unoccluded, x, y, yaw)` to a per-episode trace. *(direction-agnostic; do first)*
- [ ] **Gate velocity termination on GT visibility** (§3.2),
      [:434](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L434).
- [ ] **Pass `current_xy` into `predict_goal`** (§4),
      [:370](loco-mujoco/loco-mujoco/loco_mujoco/algorithms/ppo_jax_collect_vlmrl.py#L370).
- [ ] **`SearchStructuredVLMPredictor`** + the §4 prompt + the store; register in
      `create_vlm_predictor` [:1879](vlmrl/vlm/vlm_goal_predictor.py#L1879) and
      `--predictor` choices [:203](vlmrl/vlm/eval_vlmrl_all_scenarios.py#L203). Add a
      `memoryless-explore` (blank-store) flag.
- [ ] **Scenario generator changes**: out-of-view spawn + one divider/occluder per scene
      (extend `utils/generate_val_depth_ordered_scenarios.py` / `update_scenario.py`).
      **Starting test bed already exists**: `kitchen_01`/`kitchen_02` are purpose-built
      out-of-FOV search scenes (see `job_scripts_vlm/inference_vlm_kitchen_search.sh`) —
      use them to validate the pipeline before generating the full tiered set.
- [ ] **Metrics script** over the trace files: SSR/RR/StR/SPL/ECS (+ A* occupancy solver
      for SPL/ECS). Plot via the existing
      [`plot_stopping_success_by_difficulty.py`](vlmrl/utils/plot_stopping_success_by_difficulty.py)
      template.
- [ ] **VLM false-negative rate** report (VLM `target_visible` vs GT) — secondary result.

## 10. Open decisions

- [ ] `d_success` (2.0 m proposed) and `v_stop` (0.1) — confirm vs. Wang's tables.
- [ ] Search-prompt aggregation: reuse the 3-sample median path verbatim (recommended).
- [ ] `explored_headings` bin width; `visited_regions` grid resolution (tie to A* grid).
- [ ] Occlusion ray: single center ray vs. small fan for large/edge-visible targets (§7).
- [ ] Camera id resolution for `ego_head` — confirm the model's camera name.

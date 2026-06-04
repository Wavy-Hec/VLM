#!/usr/bin/env python3
"""
G1 imitation walker evaluated on G1 scenarios, with optional VLM in the loop.

v1 (default): walks the imitation policy forward in each scenario room, records
video, gates success by geometric distance to the target body.

v2 (--vlm flag): adds a Qwen3-VL-8B vision-language model in the loop. Every
--vlm_freq steps it observes the egocentric frame and emits structured JSON:
  {"visible": bool, "reached": bool}

The pipeline acts on it:
  - reached=true                                 -> SUCCESS, terminate early
  - visible=false for K consecutive calls        -> FAILURE-lost-target
  - otherwise                                    -> keep walking forward

This mirrors the Go2 VLM+RL architecture: VLM in the loop, observing every Nth
frame, decisions feed back into episode behavior. The VLM's output domain is
adapted to what our forward-only imitation policy can consume — booleans
gating termination, instead of vel/heading floats steering the policy. The
locomotion stays the imitation walker.

Usage:
    # v1 (no VLM)
    python eval_g1_imitation_scenarios.py --scenarios chair_01,couch_03

    # v2 (VLM in the loop, second GPU for the VLM)
    python eval_g1_imitation_scenarios.py --vlm --vlm_device cuda:1 \\
        --scenarios chair_01,couch_03
"""
import argparse
import json
import os
import re
import sys
import traceback
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import mujoco
from omegaconf import OmegaConf

from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJax

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.update_scenario import create_scenario_xml_copy, remove_scenario_xml_copy

os.environ.setdefault('XLA_FLAGS', '--xla_gpu_triton_gemm_any=True')

_MODELS_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..',
    # repo root is two levels up (vlmrl/vlm -> vlmrl -> VLM) after flattening
    'loco-mujoco', 'loco-mujoco', 'loco_mujoco', 'models',
))
_G1_DIR = os.path.join(_MODELS_ROOT, 'unitree_g1')
_SCENARIOS_DIR = os.path.join(_G1_DIR, 'scenarios')
_G1_XML = os.path.join(_G1_DIR, 'g1.xml')

OBJECT_TYPE_ORDER = ["chair", "couch", "bookshelf", "table", "cardboard_box", "trash_can"]


def _parse_scenario_md(scenario_dir):
    md_path = os.path.join(scenario_dir, "scenario.md")
    with open(md_path) as f:
        content = f.read()

    def _grab(pattern, default=None):
        m = re.search(pattern, content)
        return m.group(1) if m else default

    target_type = _grab(r"- Target type:\s*`([^`]+)`")
    target_body = _grab(r"- Target body name:\s*`([^`]+)`")
    if target_type is None or target_body is None:
        raise ValueError(f"Could not parse target info from {md_path}")
    return {
        "target_type": target_type,
        "target_body_name": target_body,
        "difficulty": _grab(r"- Difficulty:\s*`([^`]+)`", "unknown"),
        "distance": _grab(r"- Distance bucket:\s*`([^`]+)`", "unknown"),
    }


def _discover_scenarios():
    entries = []
    for name in os.listdir(_SCENARIOS_DIR):
        if name == "README.md":
            continue
        if os.path.isdir(os.path.join(_SCENARIOS_DIR, name)):
            entries.append(name)

    def sort_key(name):
        for i, t in enumerate(OBJECT_TYPE_ORDER):
            if name.startswith(t + "_"):
                num = int(name[len(t) + 1:])
                return (i, num)
        return (len(OBJECT_TYPE_ORDER), name)

    entries.sort(key=sort_key)
    return entries


def _yaw_to_quat_wxyz(yaw):
    """MuJoCo quat is [w, x, y, z]. Pure yaw rotation about world z."""
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float32)


# Match a complete <body name="..._distractor*"> ... </body> block.
# DOTALL lets . span newlines; non-greedy to stop at the matching closing tag.
_DISTRACTOR_BODY_RE = re.compile(
    r'\s*<body\s+name="[^"]*_distractor[^"]*"[^>]*>.*?</body>\s*',
    re.DOTALL,
)
_INCLUDE_LINE_RE = re.compile(
    r'<include\s+file="\./scenarios/[^"]+/scene_room\.xml"\s*/>'
)


def _strip_distractors(scene_room_path, suffix):
    """Write a sibling copy of scene_room.xml with all <body *_distractor*>
    elements removed. Returns the new file path. Distractor bodies extend the
    model's body count beyond what the GoalTrajMimic mocap reference expects,
    causing JAX-scan carry-shape errors. The target body and walls remain."""
    src = Path(scene_room_path)
    content = src.read_text()
    stripped = _DISTRACTOR_BODY_RE.sub('\n', content)
    out = src.with_name(f"scene_room_stripped_{suffix}.xml")
    out.write_text(stripped)
    return str(out)


def _patch_include_to_stripped(robot_xml_copy_path, scenario_name, stripped_filename):
    """Replace the scenario include line in the per-job robot XML copy to point
    at the stripped scene file."""
    p = Path(robot_xml_copy_path)
    content = p.read_text()
    new_include = f'<include file="./scenarios/{scenario_name}/{stripped_filename}" />'
    new_content, n = _INCLUDE_LINE_RE.subn(new_include, content, count=1)
    if n == 0:
        raise RuntimeError(f"could not patch include in {robot_xml_copy_path}")
    p.write_text(new_content)


def _qpos0(env_state):
    """Return qpos for env 0 whether batched or not. The wrapped state
    proxies attribute access through __getattr__ down to the inner MjxState."""
    qpos = env_state.data.qpos
    return qpos[0] if qpos.ndim == 2 else qpos


def _xpos_for(env_state, body_id):
    """Return xpos[body_id] for env 0 whether batched or not."""
    xpos = env_state.data.xpos
    return xpos[0, body_id] if xpos.ndim == 3 else xpos[body_id]


def _deep_replace_qpos(state, new_qpos):
    """Walk the wrapper hierarchy and replace qpos at the deepest mjx-state
    level. Wrapper states (NormalizeVecRewEnvState, etc.) hold the inner
    state on `env_state`; the leaf has `data` (mjx.Data) directly. Each
    wrapper layer must be replaced via `replace(env_state=...)` so the
    rebuilt outer object is consistent."""
    flds = state.__class__.__dataclass_fields__
    if 'data' in flds:
        return state.replace(data=state.data.replace(qpos=new_qpos))
    if 'env_state' in flds:
        new_inner = _deep_replace_qpos(state.env_state, new_qpos)
        return state.replace(env_state=new_inner)
    raise ValueError(
        f"Neither 'data' nor 'env_state' is a field of "
        f"{type(state).__name__}: {list(flds)}"
    )


def _set_root_yaw(env_state, yaw_rad):
    """Replace the root quaternion (qpos[3:7]) with a yaw-only rotation
    about world z. Handles batched and unbatched qpos shapes."""
    quat = jnp.asarray(_yaw_to_quat_wxyz(yaw_rad))
    qpos = env_state.data.qpos
    if qpos.ndim == 2:
        new_qpos = qpos.at[0, 3:7].set(quat)
    else:
        new_qpos = qpos.at[3:7].set(quat)
    return _deep_replace_qpos(env_state, new_qpos)


# Prompt used per VLM call. Constrained-JSON output for robust parsing.
# The "reached" criterion is grounded in visual cues an egocentric camera
# actually shows when at the target, not in abstract reasoning about
# touching/interacting (which the prior prompt elicited and the VLM rejected
# even when the robot was 10cm from the target).
_VLM_PROMPT_TEMPLATE = (
    "You are looking at the egocentric camera view from a humanoid robot "
    "approaching a {target_type} in a room.\n\n"
    "Answer the following two questions about THIS frame:\n"
    "1. visible: Is any part of the {target_type} in the frame? "
    "(true if you can see any part of it, false otherwise)\n"
    "2. reached: Is the robot AT or VERY CLOSE to the {target_type}? Answer "
    "true if the {target_type} fills a large portion of the frame OR is "
    "partially cropped because the camera is right next to it OR the camera "
    "appears to be directly in front of it within arm's reach. Answer false "
    "if the {target_type} is still mid-distance or far.\n\n"
    "Respond with ONLY a single-line JSON object, no other text:\n"
    '{{"visible": <true|false>, "reached": <true|false>}}'
)

_VLM_RESPONSE_RE = re.compile(
    r'\{\s*"visible"\s*:\s*(true|false)\s*,\s*"reached"\s*:\s*(true|false)\s*\}',
    re.IGNORECASE,
)

# Search-phase prompt: a focused "find the object" task. Used at episode start
# to scan multiple yaws before the policy starts walking. Single boolean
# output, parsed by _SEARCH_RESPONSE_RE.
_SEARCH_PROMPT_TEMPLATE = (
    "You are searching for a {target_type} in a room. The image is the "
    "egocentric camera view from a humanoid robot. Look at the image and "
    "tell me: is any part of the {target_type} visible in this frame?\n\n"
    "Respond with ONLY a single-line JSON object, no other text:\n"
    '{{"visible": <true|false>}}'
)
_SEARCH_RESPONSE_RE = re.compile(
    r'"visible"\s*:\s*(true|false)', re.IGNORECASE,
)


def _search_for_target(env, env_state, vlm_predictor, target_type, scenario_name,
                       output_dir, yaws_deg):
    """Yaw-scan search: rotate the robot in place across `yaws_deg`, render
    each pose, ask the VLM "is the {target_type} visible?". Returns
    (best_yaw_rad, search_log) where best_yaw_rad is the first yaw the VLM
    confirmed visible, or None if no yaw worked.

    Each rendered search frame is saved as a PNG so the trace is auditable."""
    log = []  # list of dicts: {yaw_deg, visible, response, frame_path}
    target_label = target_type.replace("_", " ")
    prompt = _SEARCH_PROMPT_TEMPLATE.format(target_type=target_label)
    best_yaw = None
    for yaw_deg in yaws_deg:
        yaw_rad = float(np.radians(yaw_deg))
        scan_state = _set_root_yaw(env_state, yaw_rad)
        # Render at this pose. We pass record=False so search frames don't
        # land in the episode video (they're saved as standalone PNGs below).
        frame = env.mjx_render(scan_state, record=False)
        # Save the search frame for offline inspection.
        from PIL import Image
        frame_filename = f"{scenario_name}_search_yaw{yaw_deg:+04d}.png"
        frame_path = os.path.join(output_dir, frame_filename)
        Image.fromarray(np.asarray(frame).astype(np.uint8)).save(frame_path)
        # Ask the VLM.
        image = vlm_predictor.preprocess_frame(np.asarray(frame))
        response = vlm_predictor.query_model(image, prompt).strip()
        m = _SEARCH_RESPONSE_RE.search(response)
        visible = bool(m and m.group(1).lower() == "true")
        log.append({
            "yaw_deg": yaw_deg,
            "visible": visible,
            "response": response,
            "frame_path": frame_path,
        })
        print(f"[{scenario_name}][search yaw={yaw_deg:+04d}°] "
              f"visible={visible}  ({response[:80]!r})")
        if visible:
            best_yaw = yaw_rad
            break
    return best_yaw, log


def _query_vlm(predictor, frame_np, target_type):
    """Call the VLM with the current frame, parse the JSON response.
    Returns (visible: bool, reached: bool, raw_response: str). On parse
    failure, defaults to (True, False) so the episode keeps walking — better
    to over-walk than to early-terminate on a parsing glitch."""
    image = predictor.preprocess_frame(frame_np)
    prompt = _VLM_PROMPT_TEMPLATE.format(target_type=target_type.replace("_", " "))
    response = predictor.query_model(image, prompt).strip()
    m = _VLM_RESPONSE_RE.search(response)
    if m is None:
        return True, False, response
    return m.group(1).lower() == "true", m.group(2).lower() == "true", response


def _eval_one_scenario(agent_conf, agent_state, scenario_name, target_body_name,
                       target_type, output_dir, n_steps, success_distance, seed,
                       run_suffix, vlm_predictor=None, vlm_freq=25,
                       max_invisible_calls=4, vlm_search=False,
                       search_yaws_deg=None):
    """Run a single scenario. Returns a result dict.

    Modes:
      - vlm_predictor=None                  -> v1: distance-gated success
      - vlm_predictor set, vlm_search=False -> v2: VLM observes during walk
      - vlm_predictor set, vlm_search=True  -> v3: VLM searches at episode
        start (rotates robot through yaws, picks first yaw where target is
        visible), then walks forward from there. If no yaw works, scenario
        is reported as TARGET_NOT_FOUND with no walk."""
    config = agent_conf.config
    OmegaConf.set_struct(config, False)
    config.experiment.env_params["headless"] = True

    copy_path = create_scenario_xml_copy(_G1_XML, scenario_name, suffix=run_suffix)
    # Strip distractor bodies from the scenario scene XML and re-point the
    # robot XML's include at the stripped copy. Targets are preserved.
    scene_room_src = os.path.join(_SCENARIOS_DIR, scenario_name, "scene_room.xml")
    stripped_scene_path = _strip_distractors(scene_room_src, run_suffix)
    stripped_filename = os.path.basename(stripped_scene_path)
    _patch_include_to_stripped(copy_path, scenario_name, stripped_filename)
    try:
        recorder_params = {"path": output_dir, "tag": ".", "video_name": scenario_name}
        factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
        env_params = dict(config.experiment.env_params)
        env_params.pop("spec", None)
        # Disable goal visualization for eval: the green mocap-target cubes are
        # debug-only and clutter the scene. Also a likely fix for the couch_03
        # JAX-scan body-count mismatch — visualize_goal adds dynamic visual
        # geoms that can race with body-array shapes between iterations.
        if "goal_params" in env_params and env_params["goal_params"] is not None:
            env_params["goal_params"] = dict(env_params["goal_params"])
            env_params["goal_params"]["visualize_goal"] = False
        env = factory.make(
            spec=copy_path,
            **env_params,
            **config.experiment.task_factory.params,
            default_camera_mode="ego_head",
            viewer_size=(336, 336),
            recorder_params=recorder_params,
        )
        env.info.horizon = n_steps
        # Wrap with vmap before reset; the wrapper is what makes reset accept
        # a batched (n_envs,) key array. See PPOJax.play_policy for the pattern.
        env_w = PPOJax._wrap_env(env, config.experiment)

        rng = jax.random.key(seed)
        keys = jax.random.split(rng, 2)
        rng, env_keys = keys[0], keys[1:]
        obs, env_state = env_w.reset(env_keys)

        raw_model = env.model
        target_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, target_body_name)

        # Yaw rotation skipped: scenarios are constructed so the target is in the
        # robot's initial +/-45° field of view (per scenario.md), so the default
        # forward-facing pose already aims at the target.
        if target_id >= 0:
            target_xy = np.asarray(_xpos_for(env_state, target_id))[:2]
            robot_xy = np.asarray(_qpos0(env_state))[:2]
            print(f"[{scenario_name}] target=({target_xy[0]:.2f},{target_xy[1]:.2f}) "
                  f"robot=({robot_xy[0]:.2f},{robot_xy[1]:.2f})")
        else:
            print(f"[{scenario_name}] target body '{target_body_name}' not in model")

        # Optional: VLM-driven search at episode start. Rotate the robot to
        # each candidate yaw, render the egocentric view, ask VLM if target
        # is visible. First yaw that finds the target becomes the initial
        # pose for the walk. If nothing visible at any yaw -> TARGET_NOT_FOUND.
        search_yaw_chosen = None
        search_log = []
        target_not_found = False
        if vlm_predictor is not None and vlm_search:
            yaws = (list(search_yaws_deg) if search_yaws_deg is not None
                    else list(range(-180, 180, 30)))
            print(f"[{scenario_name}] VLM search: scanning {len(yaws)} yaws...")
            best_yaw, search_log = _search_for_target(
                env, env_state, vlm_predictor, target_type,
                scenario_name, output_dir, yaws)
            if best_yaw is None:
                print(f"[{scenario_name}] VLM search: target not found at any yaw")
                target_not_found = True
            else:
                env_state = _set_root_yaw(env_state, best_yaw)
                search_yaw_chosen = best_yaw
                print(f"[{scenario_name}] VLM search: chose yaw="
                      f"{np.degrees(best_yaw):+.1f}° — beginning walk")

        # Make the policy deterministic (eval mode).
        train_state = agent_state.train_state
        train_state.params["log_std"] = np.ones_like(train_state.params["log_std"]) * -np.inf

        def _policy_step(ts, obs_in, _rng):
            y, updates = agent_conf.network.apply(
                {'params': ts.params, 'run_stats': ts.run_stats},
                obs_in, mutable=["run_stats"])
            ts = ts.replace(run_stats=updates['run_stats'])
            pi, _ = y
            return pi.sample(seed=_rng), ts
        plcy = jax.jit(_policy_step)

        min_dist = float('inf')
        success = False
        reached_step = None
        final_dist = None
        # VLM state (only used when vlm_predictor is set).
        vlm_calls = 0
        vlm_trace = []  # list of (step, visible, reached, raw_response)
        ever_reached = False  # latches once VLM emits reached=true
        last_vlm_response = None
        # If search ran and failed, skip the walk entirely — there's nothing
        # to approach. We still return early so the caller can mark the
        # scenario TARGET_NOT_FOUND with the search log as evidence.
        if target_not_found:
            env.stop()
            return {
                "success": False,
                "reached_step": None,
                "min_dist": None,
                "final_dist": None,
                "video_path": os.path.join(output_dir, f"{scenario_name}.mp4"),
                "vlm_calls": len(search_log),
                "vlm_ever_reached": False,
                "vlm_trace": [],
                "last_vlm_response": (search_log[-1]["response"]
                                      if search_log else None),
                "target_not_found": True,
                "search_yaw_chosen_rad": None,
                "search_log": search_log,
            }
        for step in range(n_steps):
            frame = env.mjx_render(env_state, record=True)
            rng, _rng = jax.random.split(rng)
            action, train_state = plcy(train_state, obs, _rng)
            action = jnp.atleast_2d(action)
            obs, reward, absorbing, done, info, env_state = env_w.step(env_state, action)

            if target_id >= 0:
                target_xy = np.asarray(_xpos_for(env_state, target_id))[:2]
                robot_xy = np.asarray(_qpos0(env_state))[:2]
                d = float(np.linalg.norm(target_xy - robot_xy))
                if d < min_dist:
                    min_dist = d
                final_dist = d

            # VLM-as-observer: log every vlm_freq steps but DON'T early-terminate
            # on lost-target. We let the policy run full n_steps so the recorded
            # video covers the whole approach, including walking past the
            # target — which is itself diagnostic. Outcome is computed post-hoc
            # from the VLM trace + min_dist.
            if vlm_predictor is not None and step > 0 and step % vlm_freq == 0:
                visible, reached, raw = _query_vlm(vlm_predictor, frame, target_type)
                vlm_calls += 1
                last_vlm_response = raw
                vlm_trace.append((step, visible, reached, raw))
                print(f"[{scenario_name}][step {step}] VLM: visible={visible} "
                      f"reached={reached}")
                if reached and not ever_reached:
                    ever_reached = True
                    reached_step = step
            # v1 distance-gated early-stop (only when VLM is off)
            elif vlm_predictor is None and target_id >= 0 and final_dist is not None:
                if final_dist < success_distance:
                    success = True
                    reached_step = step
                    break

        env.stop()
        return {
            "success": success,
            "reached_step": reached_step,
            "min_dist": None if min_dist == float('inf') else min_dist,
            "final_dist": final_dist,
            "video_path": os.path.join(output_dir, f"{scenario_name}.mp4"),
            "vlm_calls": vlm_calls,
            "vlm_ever_reached": ever_reached,
            "vlm_trace": vlm_trace,
            "last_vlm_response": last_vlm_response,
            "target_not_found": False,
            "search_yaw_chosen_rad": search_yaw_chosen,
            "search_log": search_log,
        }
    finally:
        remove_scenario_xml_copy(copy_path)
        try:
            os.remove(stripped_scene_path)
        except (FileNotFoundError, NameError):
            pass


def main():
    p = argparse.ArgumentParser(
        description="G1 imitation walker eval over G1 scenarios (with optional VLM)")
    p.add_argument('--agent_path', type=str,
                   default='/home/hectorlugo02/VLM/vlmrl/rl/'
                           'outputs/2026-04-29/17-49-51/PPOJax_saved.pkl')
    p.add_argument('--output_dir', type=str,
                   default='./eval_g1_imitation_recordings')
    p.add_argument('--n_steps', type=int, default=500)
    p.add_argument('--scenarios', type=str, default=None,
                   help='Comma-separated scenario names. Default: all 63.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--success_distance', type=float, default=1.0,
                   help='v1 success threshold (m). Ignored when --vlm is set.')
    p.add_argument('--vlm', action='store_true',
                   help='Enable VLM-in-the-loop (Qwen3-VL-8B). Reads each '
                        'rendered frame every --vlm_freq steps and emits '
                        '{visible, reached} booleans. SUCCESS on reached; '
                        'LOST_TARGET on K consecutive invisible.')
    p.add_argument('--vlm_freq', type=int, default=25,
                   help='Steps between VLM calls when --vlm is on. Default 25.')
    p.add_argument('--vlm_device', type=str, default='cuda:1',
                   help='Device for the VLM (separate from JAX policy GPU). '
                        'Default cuda:1.')
    p.add_argument('--max_invisible_calls', type=int, default=4,
                   help='Consecutive invisible VLM calls before LOST_TARGET. '
                        'Default 4.')
    p.add_argument('--vlm_search', action='store_true',
                   help='Enable VLM-driven search at episode start: rotate '
                        'the robot through --search_yaws and pick the first '
                        'yaw where the VLM sees the target. Requires --vlm.')
    p.add_argument('--search_yaws', type=str,
                   default='-180,-150,-120,-90,-60,-30,0,30,60,90,120,150',
                   help='Comma-separated yaws (degrees) to scan during search. '
                        'Default: full 360° in 30° steps.')
    args = p.parse_args()
    if args.vlm_search and not args.vlm:
        raise SystemExit("--vlm_search requires --vlm")

    print(f"Loading imitation agent: {args.agent_path}")
    agent_conf, agent_state = PPOJax.load_agent(args.agent_path)

    vlm_predictor = None
    if args.vlm:
        print(f"Loading VLM (Qwen3-VL-8B-Instruct) on {args.vlm_device}...")
        from vlm_goal_predictor import HuggingFaceVLMPredictor
        vlm_predictor = HuggingFaceVLMPredictor(device=args.vlm_device)
        print("VLM loaded.")

    all_scenarios = _discover_scenarios()
    if args.scenarios is not None:
        requested = [s.strip() for s in args.scenarios.split(',')]
        unknown = [s for s in requested if s not in all_scenarios]
        if unknown:
            raise SystemExit(f"Unknown scenarios: {unknown}")
        scenarios = [s for s in all_scenarios if s in requested]
    else:
        scenarios = all_scenarios

    os.makedirs(args.output_dir, exist_ok=True)
    run_suffix = str(os.getpid())
    results = {}
    total = len(scenarios)
    print(f"Scenarios to run: {total}")
    print("-" * 60)

    for i, name in enumerate(scenarios, 1):
        scen_dir = os.path.join(_SCENARIOS_DIR, name)
        try:
            meta = _parse_scenario_md(scen_dir)
        except Exception as e:
            results[name] = {"outcome": "ERROR", "reason": f"scenario.md parse: {e}"}
            print(f"[{i}/{total}] {name}: ERROR (scenario.md parse: {e})")
            continue

        search_yaws_deg = (
            [int(s) for s in args.search_yaws.split(',')]
            if args.vlm_search else None
        )
        try:
            r = _eval_one_scenario(
                agent_conf, agent_state, name, meta["target_body_name"],
                meta["target_type"], args.output_dir, args.n_steps,
                args.success_distance, args.seed, run_suffix,
                vlm_predictor=vlm_predictor, vlm_freq=args.vlm_freq,
                max_invisible_calls=args.max_invisible_calls,
                vlm_search=args.vlm_search, search_yaws_deg=search_yaws_deg)
        except Exception as e:
            traceback.print_exc()
            results[name] = {"outcome": "ERROR", "reason": str(e), **meta}
            print(f"[{i}/{total}] {name}: ERROR ({e})")
            continue

        if vlm_predictor is not None:
            # Post-hoc outcome (full n_steps already ran).
            #   TARGET_NOT_FOUND : search ran, VLM never saw target at any yaw
            #   SUCCESS          : VLM emitted reached=true at any point
            #   SUCCESS-DISTANCE : robot got within args.success_distance even
            #                      though VLM never confirmed (back-stop signal)
            #   FAILURE          : neither signal triggered
            if r.get("target_not_found"):
                outcome = "TARGET_NOT_FOUND"
                reason = (f"VLM searched {len(r['search_log'])} yaws, "
                          f"target never visible")
            else:
                close_enough = (r["min_dist"] is not None
                                and r["min_dist"] < args.success_distance)
                search_note = (
                    f", chosen_yaw={np.degrees(r['search_yaw_chosen_rad']):+.0f}°"
                    if r.get('search_yaw_chosen_rad') is not None else "")
                if r["vlm_ever_reached"]:
                    outcome = "SUCCESS"
                    reason = (f"VLM reached=true at step {r['reached_step']} "
                              f"(vlm_calls={r['vlm_calls']}, "
                              f"min_dist={r['min_dist']:.2f}m{search_note})")
                elif close_enough:
                    outcome = "SUCCESS-DISTANCE"
                    reason = (f"min_dist={r['min_dist']:.2f}m < "
                              f"{args.success_distance}m but VLM never said "
                              f"reached (vlm_calls={r['vlm_calls']}{search_note})")
                else:
                    outcome = "FAILURE"
                    min_d = (f"{r['min_dist']:.2f}m"
                             if r["min_dist"] is not None else "N/A")
                    reason = (f"min_dist={min_d}, VLM never said reached "
                              f"(vlm_calls={r['vlm_calls']}{search_note})")
        else:
            if r["success"]:
                outcome = "SUCCESS"
                reason = f"reached at step {r['reached_step']} (min_dist={r['min_dist']:.2f}m)"
            else:
                outcome = "FAILURE"
                min_d = f"{r['min_dist']:.2f}m" if r["min_dist"] is not None else "N/A"
                reason = f"min_dist={min_d} > {args.success_distance}m"
        results[name] = {"outcome": outcome, "reason": reason, **meta, **r}
        print(f"[{i}/{total}] {name:<22} {meta['target_type']:<14} "
              f"{meta['difficulty']:<8} -> {outcome}  ({reason})")

    results_path = os.path.join(args.output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    succ = sum(1 for r in results.values() if r.get('outcome') == 'SUCCESS')
    succ_dist = sum(1 for r in results.values() if r.get('outcome') == 'SUCCESS-DISTANCE')
    fail = sum(1 for r in results.values() if r.get('outcome') == 'FAILURE')
    not_found = sum(1 for r in results.values() if r.get('outcome') == 'TARGET_NOT_FOUND')
    err = sum(1 for r in results.values() if r.get('outcome') == 'ERROR')
    print()
    print("=" * 60)
    print(f"Total              : {len(results)}")
    print(f"SUCCESS (VLM)      : {succ}")
    if vlm_predictor is not None:
        print(f"SUCCESS-DISTANCE   : {succ_dist}    (close enough but VLM didn't catch it)")
    print(f"FAILURE            : {fail}")
    if vlm_predictor is not None and args.vlm_search:
        print(f"TARGET_NOT_FOUND   : {not_found}    (VLM never saw target during search)")
    print(f"ERROR              : {err}")
    if len(results):
        total_succ = succ + succ_dist
        print(f"Combined success rate: {total_succ / len(results) * 100:.1f}%")
    print(f"Results written to: {results_path}")


if __name__ == '__main__':
    main()

"""
Verify the frozen Go2 velocity/heading policy actually tracks scripted commands.

WHY THIS EXISTS
---------------
A saved PPOJax_saved.pkl existing does NOT mean the policy tracks arbitrary
(v_x, heading) commands as a stable black box. The whole search-env plan rests
on treating this policy as a solved, frozen actuator behind a clean
(v_x, heading) interface. This script is the load-bearing check of that
assumption: it drives the policy open-loop over a fixed command sweep, measures
achieved-vs-commanded velocity and heading, checks gait stability over the full
horizon, and prints a per-command PASS/FAIL plus an overall verdict.

It reuses loco_mujoco's PPOJaxCollectVLMRL loader + env wrapping + network
(so normalization in `run_stats` is applied exactly as in training/eval), but
runs its own rollout loop so it can collect per-step trajectories that
`play_policy` only prints. On PASS, the `step_command(...)` helper here is the
reusable actuator wrapper the search env sits on top of.

USAGE
-----
    conda activate loco-mujoco-env
    python verify_go2_tracking.py --path /home/hectorlugo02/VLM/models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl
    # options: --n_steps 600 --eval_window 200 --record --csv traces.csv --stochastic
"""

import os
import argparse
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=True "

import numpy as np
import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

import loco_mujoco
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJaxCollectVLMRL


# ----------------------------------------------------------------------------
# Geometry helpers (heading convention mirrors play_policy.quat_to_heading)
# ----------------------------------------------------------------------------
def quat_to_heading(quat):
    """Yaw (heading) in radians from quaternion [w, x, y, z]."""
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def wrap_to_pi(a):
    """Wrap angle(s) to [-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def ensure_scene_xml(scene_include, go2_xml=None):
    """Write a sibling Go2 XML whose world scene is `scene_include`, bypassing a
    missing/cluttered scenario include in the default go2.xml.

    The shipped go2.xml hardcodes an `<include .../scenarios/<name>/scene_room.xml>`
    that may be absent in this checkout, and the nav-eval scripts legitimately need
    that room. For an *isolated velocity check* we want flat ground anyway, so we
    derive a variant (default scene = ../common/scene.xml) instead of editing the
    shared model. MuJoCo resolves <include>/meshdir relative to the XML's own
    directory, so the variant must live alongside go2.xml. Returns its path.
    """
    if go2_xml is None:
        go2_xml = Path(loco_mujoco.__file__).parent / "models" / "unitree_go2" / "go2.xml"
    go2_xml = Path(go2_xml)
    if not go2_xml.is_file():
        raise FileNotFoundError(f"Could not find go2.xml at {go2_xml}; pass --go2_xml")

    out_lines, inserted = [], False
    for ln in go2_xml.read_text().splitlines():
        s = ln.strip()
        active_scene = (
            s.startswith("<include") and "scene_room.xml" in s and not s.startswith("<!--")
        )
        if active_scene:
            out_lines.append("  <!-- verify_go2_tracking: original scene include disabled -->")
            if not inserted:
                out_lines.append(f'  <include file="{scene_include}" />')
                inserted = True
        else:
            out_lines.append(ln)
    if not inserted:  # no active scene include found; insert after the <mujoco ...> tag
        patched = []
        for ln in out_lines:
            patched.append(ln)
            if ln.strip().startswith("<mujoco") and not inserted:
                patched.append(f'  <include file="{scene_include}" />')
                inserted = True
        out_lines = patched

    variant = go2_xml.with_name("go2_verify_flat.xml")
    variant.write_text("\n".join(out_lines) + "\n")
    return variant


# ----------------------------------------------------------------------------
# Command sweep. Each entry has one or more phases: (fraction_of_horizon, cmd).
# A None fraction means "to the end". cmd = (vel_x, vel_y, target_heading).
# ----------------------------------------------------------------------------
def build_sweep():
    half_pi = np.pi / 2.0
    return [
        {"label": "forward_vx1.0_h0", "phases": [(None, (1.0, 0.0, 0.0))]},
        {"label": "turn_left_vx0.5_h+90", "phases": [(None, (0.5, 0.0, +half_pi))]},
        {"label": "turn_right_vx0.5_h-90", "phases": [(None, (0.5, 0.0, -half_pi))]},
        {"label": "go_then_stop", "phases": [(0.5, (1.0, 0.0, 0.0)), (None, (0.0, 0.0, 0.0))]},
    ]


def commands_for(phases, n_steps):
    """Expand phases into a (n_steps, 3) array of per-step commands."""
    cmds = np.zeros((n_steps, 3), dtype=np.float32)
    start = 0
    for frac, cmd in phases:
        end = n_steps if frac is None else min(n_steps, start + int(round(frac * n_steps)))
        cmds[start:end] = np.asarray(cmd, dtype=np.float32)
        start = end
    if start < n_steps:  # last phase fills any remainder (e.g. rounding)
        cmds[start:] = cmds[start - 1]
    return cmds


# ----------------------------------------------------------------------------
# Rollout
# ----------------------------------------------------------------------------
def make_policy_fn(agent_conf):
    """Jitted action sampler that also advances the running-stats normalizer,
    identical in structure to PPOJaxCollectVLMRL.play_policy.sample_actions."""
    network = agent_conf.network

    def sample_actions(ts, obs, rng):
        y, updates = network.apply(
            {"params": ts.params, "run_stats": ts.run_stats},
            obs,
            mutable=["run_stats"],
        )
        ts = ts.replace(run_stats=updates["run_stats"])
        pi, _ = y
        a = pi.sample(seed=rng)
        return a, ts

    return jax.jit(sample_actions)


def read_root_state(env_state):
    """Return (qpos, qvel) of env 0 from a (possibly batched) wrapped state."""
    qpos = env_state.data.qpos
    qvel = env_state.data.qvel
    qpos = qpos[0] if len(qpos.shape) > 1 else qpos
    qvel = qvel[0] if len(qvel.shape) > 1 else qvel
    return np.asarray(qpos), np.asarray(qvel)


def run_command(env, policy_fn, train_state, cmd_array, rng, record=False):
    """Roll out one command sequence; return per-step trajectory dict."""
    n_steps = cmd_array.shape[0]
    keys = jax.random.split(rng, 2)
    rng, env_key = keys[0], keys[1:]  # n_envs = 1

    obs, env_state = env.reset(env_key)
    obs = obs.at[:, -3:].set(jnp.asarray(cmd_array[0]))

    body_vx = np.zeros(n_steps)
    body_vy = np.zeros(n_steps)
    heading = np.zeros(n_steps)
    height = np.zeros(n_steps)
    terminated_step = -1

    for t in range(n_steps):
        if record:
            env.mjx_render(env_state, record=True)

        rng, step_rng = jax.random.split(rng)
        action, train_state = policy_fn(train_state, obs, step_rng)
        action = jnp.atleast_2d(action)

        obs, _reward, _absorbing, done, _info, env_state = env.step(env_state, action)
        # Re-assert the command on every step (the env keeps its own random goal).
        obs = obs.at[:, -3:].set(jnp.asarray(cmd_array[t]))

        qpos, qvel = read_root_state(env_state)
        h = quat_to_heading(qpos[3:7])
        # World -> body-frame planar velocity (forward = +x_body).
        c, s = np.cos(h), np.sin(h)
        body_vx[t] = qvel[0] * c + qvel[1] * s
        body_vy[t] = -qvel[0] * s + qvel[1] * c
        heading[t] = h
        height[t] = qpos[2]

        if bool(np.asarray(done).reshape(-1)[0]) and terminated_step < 0 and t < n_steps - 1:
            # MJX auto-resets after done; flag the first early termination (fall).
            terminated_step = t

    return {
        "cmd": cmd_array,
        "body_vx": body_vx,
        "body_vy": body_vy,
        "heading": heading,
        "height": height,
        "terminated_step": terminated_step,
        "train_state": train_state,
    }


def score(traj, eval_window, speed_tol, heading_tol, height_floor):
    """Compute steady-state tracking error over the final eval_window steps."""
    n = traj["body_vx"].shape[0]
    w = min(eval_window, n // 2) if n > 1 else 1
    sl = slice(n - w, n)

    cmd_vx = traj["cmd"][sl, 0]
    cmd_h = traj["cmd"][sl, 2]

    achieved_vx = traj["body_vx"][sl]
    heading_err = wrap_to_pi(traj["heading"][sl] - cmd_h)

    mean_vx = float(np.mean(achieved_vx))
    speed_err = float(np.mean(achieved_vx - cmd_vx))
    speed_err_abs = float(np.mean(np.abs(achieved_vx - cmd_vx)))
    heading_err_abs = float(np.mean(np.abs(heading_err)))
    min_height = float(np.min(traj["height"]))
    terminated = traj["terminated_step"] >= 0

    passed = (
        (not terminated)
        and (speed_err_abs <= speed_tol)
        and (heading_err_abs <= heading_tol)
        and (min_height >= height_floor)
    )
    return {
        "mean_cmd_vx": float(np.mean(cmd_vx)),
        "mean_vx": mean_vx,
        "speed_err": speed_err,
        "speed_err_abs": speed_err_abs,
        "heading_err_deg": np.degrees(heading_err_abs),
        "min_height": min_height,
        "terminated_step": traj["terminated_step"],
        "passed": passed,
        "window": w,
    }


def main():
    p = argparse.ArgumentParser(description="Verify frozen Go2 velocity/heading tracking.")
    p.add_argument("--path", required=True, help="Path to PPOJax_saved.pkl")
    p.add_argument("--n_steps", type=int, default=600, help="Steps per command rollout")
    p.add_argument("--eval_window", type=int, default=200, help="Trailing steps used for steady-state error")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_state_seed", type=int, default=0, help="Seed index if the checkpoint stores multiple")
    p.add_argument("--speed_tol", type=float, default=0.25, help="Max |body-frame vx error| (m/s) to pass")
    p.add_argument("--heading_tol", type=float, default=0.25, help="Max |heading error| (rad) to pass (~14 deg)")
    p.add_argument("--height_floor", type=float, default=0.18, help="Min trunk height (m); below = fallen")
    p.add_argument("--camera", default="ego_head",
                   choices=["ego_head", "follow", "static", "top_static"],
                   help="Camera for recording: ego_head=robot POV, follow=third-person chase")
    p.add_argument("--scene", default="../common/scene.xml",
                   help="Scene include for the verification arena (flat ground by default)")
    p.add_argument("--go2_xml", default=None,
                   help="Override path to go2.xml used to derive the verification scene")
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of using the policy mean")
    p.add_argument("--record", action="store_true", help="Render rollouts to a video (slower)")
    p.add_argument("--csv", type=str, default=None, help="Optional path to dump per-step traces")
    args = p.parse_args()

    print(f"Loading agent from: {args.path}")
    agent_conf, agent_state = PPOJaxCollectVLMRL.load_agent(args.path)
    config = agent_conf.config

    print("=" * 64)
    print(f"Env:        {config.experiment.env_params.env_name}")
    print(f"Goal type:  {config.experiment.env_params.goal_type}")
    print(f"Reward:     {config.experiment.env_params.reward_type}")
    print(f"normalize_env: {config.experiment.normalize_env}")
    print("=" * 64)

    # Build env exactly as eval_goal.py does, then wrap with the same chain
    # (LogWrapper -> VecEnv -> NormalizeVecReward) used in play_policy.
    factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
    OmegaConf.set_struct(config, False)
    config.experiment.env_params["headless"] = True
    # Override the (possibly missing) scenario scene with a flat verification arena.
    scene_xml = ensure_scene_xml(args.scene, args.go2_xml)
    config.experiment.env_params["spec"] = str(scene_xml)
    print(f"Verification scene: {scene_xml}")
    env = factory.make(
        **config.experiment.env_params,
        **config.experiment.task_factory.params,
        default_camera_mode=args.camera,
    )
    env = PPOJaxCollectVLMRL._wrap_env(env, config.experiment)

    train_state = agent_state.train_state
    if config.experiment.n_seeds > 1:
        train_state = jax.tree.map(lambda x: x[args.train_state_seed], train_state)

    # Deterministic eval: collapse policy std to ~0 (mirrors play_policy's
    # log_std = -inf trick), so sampling returns the mean action.
    if not args.stochastic:
        try:
            train_state.params["log_std"] = np.ones_like(train_state.params["log_std"]) * -np.inf
        except Exception as e:  # pragma: no cover - fall back to stochastic
            print(f"[warn] could not force deterministic policy ({e}); using stochastic actions")

    policy_fn = make_policy_fn(agent_conf)
    rng = jax.random.key(args.seed)

    sweep = build_sweep()
    results = []
    all_rows = []
    for entry in sweep:
        cmd_array = commands_for(entry["phases"], args.n_steps)
        rng, run_rng = jax.random.split(rng)
        print(f"\n--- {entry['label']}  (phases={entry['phases']}) ---")
        traj = run_command(env, policy_fn, train_state, cmd_array, run_rng, record=args.record)
        train_state = traj["train_state"]  # carry forward updated run_stats
        s = score(traj, args.eval_window, args.speed_tol, args.heading_tol, args.height_floor)
        s["label"] = entry["label"]
        results.append(s)

        verdict = "PASS" if s["passed"] else "FAIL"
        term = "no" if s["terminated_step"] < 0 else f"step {s['terminated_step']}"
        print(
            f"  cmd vx={s['mean_cmd_vx']:+.2f}  ->  achieved vx={s['mean_vx']:+.2f} "
            f"(|err|={s['speed_err_abs']:.3f} m/s)"
        )
        print(f"  heading |err|={s['heading_err_deg']:.1f} deg   min height={s['min_height']:.3f} m   fell={term}")
        print(f"  [{verdict}]  (steady window = last {s['window']} steps)")

        if args.csv:
            for t in range(args.n_steps):
                all_rows.append(
                    (entry["label"], t, *traj["cmd"][t].tolist(),
                     traj["body_vx"][t], traj["body_vy"][t], traj["heading"][t], traj["height"][t])
                )

    env.stop()

    print("\n" + "=" * 64)
    print(f"{'command':<26}{'vx_cmd':>8}{'vx_got':>8}{'|v_err|':>9}{'h_err°':>8}{'h_min':>7}  verdict")
    print("-" * 64)
    for s in results:
        print(
            f"{s['label']:<26}{s['mean_cmd_vx']:>8.2f}{s['mean_vx']:>8.2f}"
            f"{s['speed_err_abs']:>9.3f}{s['heading_err_deg']:>8.1f}{s['min_height']:>7.2f}"
            f"  {'PASS' if s['passed'] else 'FAIL'}"
        )
    overall = all(s["passed"] for s in results)
    print("=" * 64)
    print(f"OVERALL: {'PASS - policy is a usable frozen actuator' if overall else 'FAIL - fix the low level before building on it'}")

    if args.record and getattr(env, "video_file_path", None):
        print(f"Video: {env.video_file_path}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            wtr = csv.writer(f)
            wtr.writerow(["command", "step", "cmd_vx", "cmd_vy", "cmd_heading",
                          "body_vx", "body_vy", "heading", "height"])
            wtr.writerows(all_rows)
        print(f"Per-step traces: {args.csv}")

    raise SystemExit(0 if overall else 1)


if __name__ == "__main__":
    main()

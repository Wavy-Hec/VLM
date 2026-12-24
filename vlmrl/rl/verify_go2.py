"""Check that a trained Go2 policy walks at the speed and heading it's given, on flat ground.

It exits with 1 if any of the walks fails. Run from the repo root:
python -m vlmrl.rl.verify_go2 --path models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJax

from vlmrl.rl.train import GO2_XML, flat_ground_go2

# A command is (forward m/s, sideways m/s, heading rad).
FORWARD = (1.0, 0.0, 0.0)
LEFT = (0.5, 0.0, np.pi / 2)
RIGHT = (0.5, 0.0, -np.pi / 2)
STOP = (0.0, 0.0, 0.0)

# The commands for the first and second half of each walk.
WALKS = {
    "forward_vx1.0_h0": (FORWARD, FORWARD),
    "turn_left_vx0.5_h+90": (LEFT, LEFT),
    "turn_right_vx0.5_h-90": (RIGHT, RIGHT),
    "go_then_stop": (FORWARD, STOP),
}
TRACE_COLUMNS = ["cmd_vx", "cmd_vy", "cmd_heading", "body_vx", "body_vy", "heading", "height"]


def load_policy(args):
    """The settings the policy was trained with, a function that runs it, and its weights."""
    agent_conf, agent_state = PPOJax.load_agent(args.path)
    settings, train_state = agent_conf.config.experiment, agent_state.train_state
    if settings.n_seeds > 1:
        train_state = jax.tree.map(lambda x: x[args.train_state_seed], train_state)

    @jax.jit
    def policy(train_state, obs, rng):
        """Pick an action, and update the running averages that normalize the observations."""
        variables = {"params": train_state.params, "run_stats": train_state.run_stats}
        (actions, _), updates = agent_conf.network.apply(variables, obs, mutable=["run_stats"])
        action = actions.sample(seed=rng) if args.stochastic else actions.mode()
        # The network drops the batch dimension when there is only one robot.
        return jnp.atleast_2d(action), train_state.replace(run_stats=updates["run_stats"])

    return settings, policy, train_state


def build_env(settings, args):
    """The environment the policy was trained in, on flat ground and seen through args.camera."""
    env_params = dict(settings.env_params, headless=True, default_camera_mode=args.camera)
    env_params["spec"] = str(flat_ground_go2(args.go2_xml, args.scene))
    factory = TaskFactory.get_factory_cls(settings.task_factory.name)
    env = factory.make(**env_params, **settings.task_factory.params)
    return PPOJax._wrap_env(env, settings)


def body_motion(env_state):
    """The robot's forward and sideways speed (m/s), heading (rad) and height (m)."""
    qpos, qvel = np.asarray(env_state.data.qpos)[0], np.asarray(env_state.data.qvel)[0]
    w, x, y, z = qpos[3:7]
    heading = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    forward = qvel[0] * np.cos(heading) + qvel[1] * np.sin(heading)
    sideways = -qvel[0] * np.sin(heading) + qvel[1] * np.cos(heading)
    return forward, sideways, heading, qpos[2]


def walk(env, policy, train_state, commands, rng, record):
    """Follow one command per step. Returns the trace, the step it fell at and the train state."""
    rng, reset_rng = jax.random.split(rng)
    obs, env_state = env.reset(reset_rng[None])
    # The last three observations are the command, which the simulator fills in at random.
    obs = obs.at[:, -3:].set(commands[0])
    rows, fell_at = [], None
    for step, command in enumerate(commands):
        if record:
            env.mjx_render(env_state, record=True)
        rng, action_rng = jax.random.split(rng)
        action, train_state = policy(train_state, obs, action_rng)
        obs, _, _, done, _, env_state = env.step(env_state, action)
        obs = obs.at[:, -3:].set(command)
        rows.append((*command, *body_motion(env_state)))
        # An episode that ends on the last step may only have run out of time.
        if done[0] and fell_at is None and step < len(commands) - 1:
            fell_at = step
    return pd.DataFrame(rows, columns=TRACE_COLUMNS, dtype=float), fell_at, train_state


def check_walk(name, trace, fell_at, args):
    """Compare the end of a walk with its command, print the result and return whether it passed."""
    end = trace.tail(min(args.eval_window, len(trace) // 2))
    speed_error = (end.body_vx - end.cmd_vx).abs().mean()
    # Wrapped, so that 179 and -179 degrees are 2 degrees apart.
    heading_error = ((end.heading - end.cmd_heading + np.pi) % (2 * np.pi) - np.pi).abs().mean()
    lowest = trace.height.min()
    passed = (
        fell_at is None
        and speed_error <= args.speed_tol
        and heading_error <= args.heading_tol
        and lowest >= args.height_floor
    )
    fall = "" if fell_at is None else f", fell at step {fell_at}"
    print(
        f"{name:<21}  {'PASS' if passed else 'FAIL'}  "
        f"{end.body_vx.mean():.2f} m/s for {end.cmd_vx.mean():.2f} (error {speed_error:.3f}), "
        f"heading error {np.degrees(heading_error):.1f} deg, lowest {lowest:.3f} m{fall}"
    )
    return passed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", required=True, help="the PPOJax_saved.pkl to check")
    parser.add_argument("--n_steps", type=int, default=600, help="steps in each walk")
    parser.add_argument("--eval_window", type=int, default=200, help="steps scored at the end")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train_state_seed", type=int, default=0, help="which seed's policy")
    parser.add_argument("--speed_tol", type=float, default=0.25, help="allowed error in m/s")
    parser.add_argument("--heading_tol", type=float, default=0.25, help="allowed error in rad")
    parser.add_argument("--height_floor", type=float, default=0.18, help="lowest it may sink, in m")
    parser.add_argument(
        "--camera", default="ego_head", choices=["ego_head", "follow", "static", "top_static"]
    )
    parser.add_argument("--scene", default="../common/scene.xml", help="relative to go2.xml")
    parser.add_argument("--go2_xml", type=Path, default=GO2_XML)
    parser.add_argument("--stochastic", action="store_true", help="sample actions, not the mean")
    parser.add_argument("--record", action="store_true", help="save a video")
    parser.add_argument("--csv", type=Path, help="save every step of every walk here")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Checking {args.path}")
    settings, policy, train_state = load_policy(args)
    env = build_env(settings, args)

    rng = jax.random.key(args.seed)
    half = round(args.n_steps / 2)
    traces, passed = {}, []
    for name, halves in WALKS.items():
        commands = np.repeat(np.float32(halves), [half, args.n_steps - half], axis=0)
        rng, walk_rng = jax.random.split(rng)
        trace, fell_at, train_state = walk(
            env, policy, train_state, commands, walk_rng, args.record
        )
        traces[name] = trace
        passed.append(check_walk(name, trace, fell_at, args))
    env.stop()

    print("Overall:", "PASS" if all(passed) else "FAIL")
    if args.record:
        print(f"Video: {env.video_file_path}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(traces, names=["command", "step"]).to_csv(args.csv)
        print(f"Traces: {args.csv}")
    raise SystemExit(0 if all(passed) else 1)


if __name__ == "__main__":
    main()

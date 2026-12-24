"""Walk the G1 humanoid straight ahead in every G1 scene and record whether it reaches the target.

The walking policy copies a motion-capture clip and can't steer. What counts as reaching the target:

    python -m vlmrl.vlm.evaluate_g1                      getting within --success_distance of it
    python -m vlmrl.vlm.evaluate_g1 --vlm                Qwen saying so from the camera picture
    python -m vlmrl.vlm.evaluate_g1 --vlm --vlm_search   the same, after Qwen picks a direction

With --vlm, a walk that gets within --success_distance while Qwen never says so is a
SUCCESS-DISTANCE. A search that never finds the target is a TARGET_NOT_FOUND.

Falls are not noticed. When the robot falls, or faces more than about 38 degrees away from its clip,
the simulator resets it and the target to the same spot, so the distance reads 0 and the walk counts
as reaching the target. With --vlm_search that happens on the first step, and the robot walks
straight ahead after all, unless Qwen saw the target at -30, 0 or 30 degrees.

Results go to --output_dir, with a video of every walk, or the search pictures with --vlm_search.
The G1 scenes and the walking checkpoint are not public.
"""

import argparse
import json
import os
import re
import traceback
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from functools import partial

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import torch
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJax
from PIL import Image

from vlmrl.scenes import choose_scenes, read_scene, robot_in_scene, scene_dir, swap_scene
from vlmrl.vlm.qwen import Qwen

WATCH_PROMPT = (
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
WATCH_REPLY = re.compile(
    r'\{\s*"visible"\s*:\s*(true|false)\s*,\s*"reached"\s*:\s*(true|false)\s*\}', re.IGNORECASE
)

SEARCH_PROMPT = (
    "You are searching for a {target_type} in a room. The image is the "
    "egocentric camera view from a humanoid robot. Look at the image and "
    "tell me: is any part of the {target_type} visible in this frame?\n\n"
    "Respond with ONLY a single-line JSON object, no other text:\n"
    '{{"visible": <true|false>}}'
)
SEARCH_REPLY = re.compile(r'"visible"\s*:\s*(true|false)', re.IGNORECASE)

DISTRACTOR = re.compile(r'\s*<body\s+name="[^"]*_distractor[^"]*"[^>]*>.*?</body>\s*', re.DOTALL)


@contextmanager
def scene_without_distractors(name):
    """Yield a G1 XML with this scene but no distractors.

    When the simulator follows a motion-capture clip, it crashes on a scene with a second object.
    """
    tag = str(os.getpid())
    room = scene_dir("g1", name) / "scene_room.xml"
    bare_room = room.with_name(f"scene_room_stripped_{tag}.xml")
    with robot_in_scene("g1", name, tag) as robot_xml:
        robot_xml.write_text(swap_scene(robot_xml, f"./scenarios/{name}/{bare_room.name}"))
        bare_room.write_text(DISTRACTOR.sub("\n", room.read_text()))
        try:
            yield robot_xml
        finally:
            bare_room.unlink()


def make_env(args, name, robot_xml, experiment):
    """The simulator as in training, but with this scene and filmed from the robot's head."""
    settings = {
        **experiment.env_params,
        **experiment.task_factory.params,
        "spec": str(robot_xml),
        "headless": True,
        "goal_params": {**experiment.env_params.goal_params, "visualize_goal": False},
        "default_camera_mode": "ego_head",
        "viewer_size": (336, 336),
        "recorder_params": {"path": args.output_dir, "tag": ".", "video_name": name},
    }
    env = TaskFactory.get_factory_cls(experiment.task_factory.name).make(**settings)
    # At the horizon the simulator resets the robot and the target to (0, 0), which would look like
    # reaching it, so the horizon has to be further away than the walk is long.
    env.info.horizon = args.n_steps + 1
    return env


def act(network, policy_state, obs):
    """The policy's most likely action, and its state with updated averages of its inputs."""
    variables = {"params": policy_state.params, "run_stats": policy_state.run_stats}
    (action, _), updates = network.apply(variables, obs, mutable=["run_stats"])
    return jnp.atleast_2d(action.mode()), policy_state.replace(run_stats=updates["run_stats"])


def with_qpos(state, qpos):
    """A copy of the state with new joint positions. Wrappers keep the inner state in env_state."""
    if hasattr(state, "env_state"):
        return state.replace(env_state=with_qpos(state.env_state, qpos))
    return state.replace(data=state.data.replace(qpos=qpos))


class G1:
    """The robot in one scene. The simulator runs batches, so index 0 is the only robot."""

    def __init__(self, env, conf, agent, target_body, seed):
        self.env = env
        self.simulator = PPOJax._wrap_env(env, conf.config.experiment)
        # The same start as PPOJax.play_policy with this seed.
        _, reset_rng = jax.random.split(jax.random.key(seed))
        self.obs, self.state = self.simulator.reset(reset_rng[None])
        self.act = jax.jit(partial(act, conf.network))
        self.policy_state = agent.train_state
        self.target_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, target_body)
        if self.target_id < 0:
            print(f"No body called {target_body} in this scene, so distances are not measured")

    def camera(self, record):
        """The view from the robot's head. No video is made if the first view isn't recorded."""
        return self.env.mjx_render(self.state, record=record)

    def face(self, yaw):
        """Turn on the spot to this yaw, in radians."""
        quaternion = jnp.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])  # w, x, y, z
        self.state = with_qpos(self.state, self.state.data.qpos.at[0, 3:7].set(quaternion))

    def step(self):
        action, self.policy_state = self.act(self.policy_state, self.obs)
        self.obs, _, _, _, _, self.state = self.simulator.step(self.state, action)

    def distance(self):
        """Meters to the target, seen from above."""
        data = self.state.data
        return float(np.linalg.norm(data.xpos[0, self.target_id, :2] - data.qpos[0, :2]))


def ask(qwen, frame, target, prompt, pattern, unreadable):
    """Qwen's true/false answers, or `unreadable` if it gave none, followed by its whole reply."""
    reply = qwen.ask([frame], prompt.format(target_type=target))
    found = pattern.search(reply)
    answers = [word.lower() == "true" for word in found.groups()] if found else unreadable
    return *answers, reply


def search(args, name, robot, qwen, target):
    """Turn on the spot until Qwen sees the target. Returns a record of every look."""
    looks = []
    for yaw in args.search_yaws:
        robot.face(np.radians(yaw))
        frame = robot.camera(record=False)
        picture = os.path.join(args.output_dir, f"{name}_search_yaw{yaw:+04d}.png")
        Image.fromarray(frame).save(picture)
        visible, reply = ask(qwen, frame, target, SEARCH_PROMPT, SEARCH_REPLY, unreadable=[False])
        looks.append({"yaw_deg": yaw, "visible": visible, "response": reply, "frame_path": picture})
        print(f"{name} yaw {yaw}: visible={visible}")
        if visible:
            break
    return looks


def walk(args, name, robot, qwen, target):
    """Walk and note Qwen's answers and the distance. Qwen saying reached does not end the walk."""
    trace, distances = [], []
    for step in range(args.n_steps):
        frame = robot.camera(record=True)
        robot.step()
        if robot.target_id >= 0:
            distances.append(robot.distance())
        if qwen and step > 0 and step % args.vlm_freq == 0:
            visible, reached, reply = ask(
                qwen, frame, target, WATCH_PROMPT, WATCH_REPLY, unreadable=[True, False]
            )
            trace.append((step, visible, reached, reply))
            print(f"{name} step {step}: visible={visible} reached={reached}")
        if not qwen and distances and distances[-1] < args.success_distance:
            break
    return trace, distances


def measure(args, name, looks, trace, distances):
    """What results.json keeps of a finished scene."""
    lost = bool(looks) and not looks[-1]["visible"]
    replies = [look["response"] for look in looks] if lost else [reply for *_, reply in trace]
    if args.vlm:
        arrivals = [step for step, _, reached, _ in trace if reached]
    else:
        arrivals = [step for step, d in enumerate(distances) if d < args.success_distance]
    return {
        "success": bool(arrivals) and not args.vlm,
        "reached_step": arrivals[0] if arrivals else None,
        "min_dist": min(distances, default=None),
        "final_dist": distances[-1] if distances else None,
        "video_path": os.path.join(args.output_dir, f"{name}.mp4"),
        "vlm_calls": len(replies),
        "vlm_ever_reached": bool(arrivals) and args.vlm,
        "vlm_trace": trace,
        "last_vlm_response": replies[-1] if replies else None,
        "target_not_found": lost,
        "search_yaw_chosen_rad": np.radians(looks[-1]["yaw_deg"]) if looks and not lost else None,
        "search_log": looks,
    }


def judge(args, row):
    """The outcome of a finished scene and the reason for it."""
    step, yaw = row["reached_step"], row["search_yaw_chosen_rad"]
    calls = f"vlm_calls={row['vlm_calls']}"
    nearest = "N/A" if row["min_dist"] is None else f"{row['min_dist']:.2f}m"
    turned = "" if yaw is None else f", chosen_yaw={np.degrees(yaw):+.0f}°"
    if row["target_not_found"]:
        return "TARGET_NOT_FOUND", f"VLM searched {row['vlm_calls']} yaws, target never visible"
    if row["success"]:
        return "SUCCESS", f"reached at step {step} (min_dist={nearest})"
    if row["vlm_ever_reached"]:
        return "SUCCESS", f"VLM reached=true at step {step} ({calls}, min_dist={nearest}{turned})"
    if not args.vlm:
        return "FAILURE", f"min_dist={nearest} > {args.success_distance}m"
    silent = f"VLM never said reached ({calls}{turned})"
    if row["min_dist"] is not None and row["min_dist"] < args.success_distance:
        return "SUCCESS-DISTANCE", f"min_dist={nearest} < {args.success_distance}m but {silent}"
    return "FAILURE", f"min_dist={nearest}, {silent}"


def evaluate(args, name, conf, agent, qwen):
    """The scene's entry in results.json. If something breaks, the entry says what."""
    scene, looks, trace, distances = {}, [], [], []
    torch.manual_seed(args.seed)  # Qwen samples its replies
    try:
        scene = read_scene("g1", name)
        target = scene["target_type"].replace("_", " ")
        with scene_without_distractors(name) as robot_xml:
            env = make_env(args, name, robot_xml, conf.config.experiment)
            robot = G1(env, conf, agent, scene["target_body_name"], args.seed)
            if args.vlm_search:
                looks = search(args, name, robot, qwen, target)
            if not looks or looks[-1]["visible"]:
                trace, distances = walk(args, name, robot, qwen, target)
            env.stop()
    except Exception as error:
        traceback.print_exc()
        reason = str(error) if scene else f"scenario.md parse: {error}"
        return {"outcome": "ERROR", "reason": reason, **scene}
    row = measure(args, name, looks, trace, distances)
    outcome, reason = judge(args, row)
    return {"outcome": outcome, "reason": reason, **scene, **row}


def parse_args():
    parser = argparse.ArgumentParser(description="Score the G1 walking policy in the G1 scenes.")
    add = parser.add_argument
    add("--agent_path", default="vlmrl/rl/outputs/2026-04-29/17-49-51/PPOJax_saved.pkl")
    add("--output_dir", default=f"outputs/evaluate_g1_{datetime.now():%Y%m%d_%H%M%S}")
    add("--n_steps", type=int, default=500, help="simulation steps per scene")
    add("--scenarios", help="comma-separated scene names (default: all of them)")
    add("--seed", type=int, default=0)
    add("--success_distance", type=float, default=1.0, help="meters that count as close")
    add("--vlm", action="store_true", help="let Qwen say when the target is reached")
    add("--vlm_freq", type=int, default=25, help="steps between questions to Qwen")
    add("--vlm_device", help="where Qwen runs, on the last GPU if left out")
    add("--vlm_search", action="store_true", help="first turn until Qwen sees the target")
    add(
        "--search_yaws",
        default="-180,-150,-120,-90,-60,-30,0,30,60,90,120,150",
        help="headings to try, in degrees, written with an equals sign: --search_yaws=-90,0,90",
    )
    args = parser.parse_args()
    args.search_yaws = [int(yaw) for yaw in args.search_yaws.split(",")]
    if args.vlm_search and not args.vlm:
        raise SystemExit("--vlm_search requires --vlm")
    return args


def main():
    args = parse_args()
    names = choose_scenes("g1", args.scenarios)
    os.makedirs(args.output_dir, exist_ok=True)

    conf, agent = PPOJax.load_agent(args.agent_path)
    qwen = Qwen(device=args.vlm_device) if args.vlm else None

    results = {}
    for i, name in enumerate(names, 1):
        row = results[name] = evaluate(args, name, conf, agent, qwen)
        print(f"[{i}/{len(names)}] {name}: {row['outcome']} ({row['reason']})")
        with open(os.path.join(args.output_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2)
    counts = Counter(row["outcome"] for row in results.values())
    print(", ".join(f"{count} {outcome}" for outcome, count in counts.items()))


if __name__ == "__main__":
    main()

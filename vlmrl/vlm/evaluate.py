"""Walk the robot to the target in every scene while a navigator steers, and score each walk.

    python -m vlmrl.vlm.evaluate --scenarios chair_01 --predictor search

Saves a video of each scene and one results.json in --output_dir. The walking policy has to follow a
speed and a heading. evaluate_g1.py is for the G1 policy that can't.
"""

import argparse
import json
import os
import subprocess
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import jax
import torch
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJaxCollectVLMRL

from vlmrl.scenes import ROBOTS, choose_scenes, read_scene, robot_in_scene
from vlmrl.vlm.navigators import make_navigator
from vlmrl.vlm.qwen import MODEL, Qwen

GO2_POLICY = "models/go2/2026-03-06/15-45-06/PPOJax_saved.pkl"
FRAME_SIZE = (336, 336)  # pixels
EPISODE_FIELDS = ["outcome", "reason", "steps", "speed", "dist", "collision", "target_collision"]
THREE_PROMPTS = ["discrete_heading", "direct_stop"]  # options of every ThreePrompts navigator
NAVIGATOR_OPTIONS = {  # the options each --predictor takes
    "huggingface": [],
    "history_single": ["history_size"],
    "twopass": THREE_PROMPTS,
    "history": [*THREE_PROMPTS, "history_size"],
    "search": [*THREE_PROMPTS, "history_size", "max_search_steps"],
    "search_structured": [*THREE_PROMPTS, "max_search_steps", "memoryless", "invalidation"],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Walk the robot to the target in every scene and score each walk.",
        epilog="* does nothing with huggingface and history_single, which ask one question",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    folder = f"outputs/evaluate_{datetime.now():%Y%m%d_%H%M%S}"
    add("--robot", default="go2", choices=sorted(ROBOTS), help="robot that walks")
    add("--agent_path", default=GO2_POLICY, help="walking policy trained for that robot")
    add("--scenarios", help="names such as chair_01,couch_03, or every scene if left out")
    add("--output_dir", default=folder, help="for videos and results.json")
    add("--n_steps", type=int, default=500, help="simulation steps per scene")
    add("--seed", type=int, default=0, help="for the simulator, the walking policy and Qwen")
    add("--deterministic", action="store_true", help="walk without noise in the actions")
    add(
        "--success_distance",
        dest="success_distance_threshold",
        type=float,
        default=1.0,
        help="meters from the target that count as reached",
    )
    add(
        "--success_velocity",
        dest="success_velocity_threshold",
        type=float,
        default=0.1,
        help="passed to the simulator, which ignores it",
    )
    add(
        "--low_velocity_threshold",
        type=float,
        default=0.1,
        help="end the walk when the average speed falls below this many meters per second",
    )
    add("--low_velocity_window", type=int, default=100, help="steps in that average, 0 for never")
    add("--vlm_model", default=MODEL, help="Qwen model from Hugging Face")
    add("--vlm_bits", type=int, default=16, choices=[16, 8, 4], help="fewer bits use less memory")
    add("--vlm_device", help="device that runs Qwen, the last GPU if left out")
    add("--vlm_update_freq", type=int, default=10, help="simulation steps between two looks")
    add("--predictor", default="huggingface", choices=NAVIGATOR_OPTIONS, help="kind of navigator")
    add("--discrete_heading", action="store_true", help="ask for one of five turns, not a number*")
    add("--direct_stop", action="store_true", help="ask whether to stop, not for a box*")
    add("--history_size", type=int, default=4, help="past frames to show, one fewer for search")
    add("--max_search_steps", type=int, default=30, help="looks before a search gives up")
    add("--memoryless", action="store_true", help="search_structured: keep the notes empty")
    add("--no_invalidation", action="store_true", help="search_structured: never take a note back")
    return parser.parse_args()


def build_navigator(args):
    settings = {**vars(args), "invalidation": not args.no_invalidation}
    options = {name: settings[name] for name in NAVIGATOR_OPTIONS[args.predictor]}
    qwen = Qwen(args.vlm_device, args.vlm_model, args.vlm_bits)
    return make_navigator(args.predictor, qwen, **options)


def git_commit():
    """The version of the code, ending in -dirty if it has uncommitted changes."""
    describe = "git describe --always --dirty --abbrev=40"
    # Through a shell, a machine without git only gives an empty answer.
    return subprocess.run(describe, shell=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def make_env(experiment, robot_file, output_dir, name):
    """The simulator the policy was trained in, with one scene, filming what the robot sees."""
    params = {**experiment.env_params, "headless": True, "spec": str(robot_file)}
    return TaskFactory.get_factory_cls(experiment.task_factory.name).make(
        **params,
        **experiment.task_factory.params,
        default_camera_mode="ego_head",
        viewer_size=FRAME_SIZE,
        show_visual_geoms=False,  # or the simulator can draw a goal arrow into Qwen's picture
        # The recorder saves to path/tag/video_name.mp4.
        recorder_params={"path": output_dir, "tag": ".", "video_name": name},
    )


def walk(args, name, scene, agent, navigator):
    """One episode in the simulator, which also decides how it went."""
    agent_conf, agent_state = agent
    navigator.start_episode(scene["target_type"].replace("_", " "))
    # Seeded for each scene, so a scene goes the same way whichever scenes ran before it.
    torch.manual_seed(args.seed)
    min_speed = args.low_velocity_threshold if args.low_velocity_window > 0 else None
    with robot_in_scene(args.robot, name, os.getpid()) as robot_file:
        env = make_env(agent_conf.config.experiment, robot_file, args.output_dir, name)
        # One step late, or the simulator resets the robot before a time-out is scored.
        env.info.horizon = args.n_steps + 1
        return PPOJaxCollectVLMRL.play_policy(
            env,
            agent_conf,
            agent_state,
            n_envs=1,
            n_steps=args.n_steps,
            record=True,
            rng=jax.random.key(args.seed),
            deterministic=args.deterministic,
            vlm_predictor=navigator,
            vlm_update_frequency=args.vlm_update_freq,
            target_body_name=scene["target_body_name"],
            success_distance_threshold=args.success_distance_threshold,
            success_velocity_threshold=args.success_velocity_threshold,
            low_velocity_threshold=min_speed,
            low_velocity_window=args.low_velocity_window,
        )


def evaluate_scene(args, name, agent, navigator):
    """What results.json says about one scene. An error is written down, so the run goes on."""
    result = {
        "scenario": name,
        "target_type": "unknown",
        "target_body_name": "unknown",
        "difficulty": "unknown",
    }
    try:
        scene = read_scene(args.robot, name)
        result |= scene
        episode = walk(args, name, scene, agent, navigator)
        result["video_path"] = os.path.join(args.output_dir, f"{name}.mp4")
        result |= {field: episode[field] for field in EPISODE_FIELDS}
        result["vlm_time_total_s"] = round(navigator.seconds, 2)
        result["vlm_call_count"] = navigator.looks
        result["vlm_time_per_call_s"] = round(navigator.seconds / navigator.looks, 2)
    except Exception as error:
        traceback.print_exc()
        result |= {"outcome": "ERROR", "reason": str(error)}
    return result


def save_results(output_dir, metadata, results):
    """Runs after every scene, so a job that is cut off keeps the ones it finished."""
    metadata = {
        **metadata,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "outcome_counts": Counter(result["outcome"] for result in results.values()),
    }
    text = json.dumps({"metadata": metadata, "results": results}, indent=2)
    Path(output_dir, "results.json").write_text(text)


def print_summary(results):
    print(f"\n{'scene':<18}{'outcome':<9}{'steps':>5}  reason")
    for name, result in results.items():
        first_line = result["reason"].partition("\n")[0]
        print(f"{name:<18}{result['outcome']:<9}{result.get('steps', '-'):>5}  {first_line}")
    outcomes = [result["outcome"] for result in results.values()]
    kinds = ["SUCCESS", "PARTIAL", "FAILURE", "ERROR"]
    totals = ", ".join(f"{outcomes.count(kind)} {kind}" for kind in kinds)
    print(f"{len(results)} scenes: {totals}")


def main():
    args = parse_args()
    names = choose_scenes(args.robot, args.scenarios)
    metadata = {
        **vars(args),
        "git_commit": git_commit(),
        "total_scenarios": len(names),
    }
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"{len(names)} scenes, {args.predictor} navigator")

    agent = PPOJaxCollectVLMRL.load_agent(args.agent_path)
    navigator = build_navigator(args)
    results = {}
    for number, name in enumerate(names, 1):
        results[name] = evaluate_scene(args, name, agent, navigator)
        save_results(args.output_dir, metadata, results)
        print(f"[{number}/{len(names)}] {name}: {results[name]['outcome']}")
    print_summary(results)
    print(f"Videos and results.json are in {args.output_dir}")


if __name__ == "__main__":
    main()

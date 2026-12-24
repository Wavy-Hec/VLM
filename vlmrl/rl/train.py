"""Train a walking policy with PPO or AMP, whichever its config names, then record a video of it.

Run from the repo root: python -m vlmrl.rl.train --config-name go2 (or g1_imitation, g1_amp).
The policy is saved in vlmrl/rl/outputs/<date>/<time>/ and the metrics go to Weights & Biases.
"""

from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import wandb
from hydra.core.hydra_config import HydraConfig
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import AMPJax, PPOJax
from loco_mujoco.trajectory import Trajectory
from loco_mujoco.utils import MetricsHandler
from omegaconf import OmegaConf

from vlmrl.scenes import robot_xml, swap_scene

ALGORITHMS = {"PPOJax": PPOJax, "AMPJax": AMPJax}
GO2_XML = robot_xml("go2")
# Delete this file after changing the clip, the robot or the goal in g1_amp.yaml.
EXPERT_DATASET = Path(__file__).with_name("expert_traj.npz")


def flat_ground_go2(go2_xml=GO2_XML, ground="../common/scene.xml"):
    """Write a copy of the Go2 model that stands on flat ground instead of in a furnished room."""
    # The paths in the model are relative, so the copy has to sit next to the original.
    flat_xml = go2_xml.with_name("go2_flat_ground.xml")
    flat_xml.write_text(swap_scene(go2_xml, ground))
    return flat_xml


def load_expert_dataset(env):
    """The clip as the robot would observe it. Slow to compute, so it's saved for the next run."""
    if EXPERT_DATASET.exists():
        saved = Trajectory.load(EXPERT_DATASET)
        env.load_trajectory(saved)
        return saved.transitions
    dataset = env.create_dataset()
    clip = env.th.traj
    Trajectory(clip.info, clip.data, dataset, env.obs_container).save(EXPERT_DATASET)
    return dataset


def choose_algorithm(env, config):
    """The algorithm the config names, its settings, and the function that trains with them."""
    algorithm = ALGORITHMS[config.experiment.algorithm]
    agent_conf = algorithm.init_agent_conf(env, config)
    validation = None
    if algorithm is AMPJax:
        agent_conf = agent_conf.add_expert_dataset(load_expert_dataset(env))
        # PPO never gets this handler, so there validation.active only logs zeros.
        if config.experiment.validation.active:
            validation = MetricsHandler(config, env)
    return algorithm, agent_conf, algorithm.build_train_fn(env, agent_conf, mh=validation)


def validation_row(validation, update):
    row = {
        "Validation Info/Mean Episode Return": validation.mean_episode_return[update],
        "Validation Info/Mean Episode Length": validation.mean_episode_length[update],
    }
    for measure in ("euclidean_distance", "dynamic_time_warping", "discrete_frechet_distance"):
        for quantity, values in vars(getattr(validation, measure)).items():
            if values.size > 0:
                row[f"Validation Measures/{measure}/{quantity}"] = values[update]
    return row


def log_metrics(run, settings, out):
    """Send one row per policy update to Weights & Biases, averaged over the seeds."""
    metrics = out["training_metrics"], out["validation_metrics"]
    # With a single seed there is no seed axis, so atleast_2d adds one.
    training, validation = jax.tree.map(lambda x: jnp.mean(jnp.atleast_2d(x), axis=0), metrics)
    for update in range(len(training.mean_episode_return)):
        row = {
            "Mean Episode Return": training.mean_episode_return[update],
            "Mean Episode Length": training.mean_episode_length[update],
        }
        if settings.algorithm == "AMPJax":
            row["Discriminator/Output Policy"] = training.discriminator_output_policy[update]
            row["Discriminator/Output Expert"] = training.discriminator_output_expert[update]
        # init_agent_conf adds validation_interval to the settings.
        if settings.validation.active and (update + 1) % settings.validation_interval == 0:
            row |= validation_row(validation, update)
        run.log(row, step=int(training.max_timestep[update]))


@hydra.main(version_base=None, config_path="configs")
def main(config):
    settings = config.experiment
    if settings.env_params.get("spec") == "flat":
        settings.env_params.spec = str(flat_ground_go2())
    run = wandb.init(
        project=config.wandb.project,
        config=OmegaConf.to_container(config, resolve=True, throw_on_missing=True),
    )

    factory = TaskFactory.get_factory_cls(settings.task_factory.name)
    env = factory.make(**settings.env_params, **settings.task_factory.params)
    algorithm, agent_conf, train = choose_algorithm(env, config)

    keys = jnp.stack([jax.random.PRNGKey(seed) for seed in range(1, settings.n_seeds + 1)])
    out = jax.jit(jax.vmap(train))(keys) if settings.n_seeds > 1 else jax.jit(train)(keys[0])
    agent_state = out["agent_state"]
    folder = HydraConfig.get().runtime.output_dir
    checkpoint = algorithm.save_agent(folder, agent_conf, agent_state)
    run.config.update({"agent_save_path": checkpoint})
    if not settings.debug:
        log_metrics(run, settings, out)

    algorithm.play_policy(
        env,
        agent_conf,
        agent_state,
        deterministic=True,
        n_steps=1000,
        n_envs=20,
        record=True,
        train_state_seed=0,
    )
    run.log({"Agent Video": wandb.Video(env.video_file_path)})
    run.finish()


if __name__ == "__main__":
    main()

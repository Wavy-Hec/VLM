"""
Stock LocoMuJoCo AMP trainer (matches upstream train_amp.py).
No warm-start, no surgery — for baseline comparison runs only.
"""
import os
import sys
import jax
import jax.numpy as jnp
import wandb
from dataclasses import fields
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import AMPJax
from loco_mujoco.utils.metrics import QuantityContainer
from loco_mujoco.utils import MetricsHandler
from loco_mujoco.trajectory import Trajectory

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict
import traceback


@hydra.main(version_base=None, config_path="./", config_name="conf")
def experiment(config: DictConfig):
    try:

        expert_dataset_path = "expert_traj.npz"

        os.environ['XLA_FLAGS'] = (
            '--xla_gpu_triton_gemm_any=True ')

        result_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

        wandb.login()
        config_dict = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        run = wandb.init(project=config.wandb.project, config=config_dict)

        factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
        env = factory.make(**config.experiment.env_params, **config.experiment.task_factory.params)

        if not os.path.exists(expert_dataset_path):
            expert_dataset = env.create_dataset()
            new_traj = Trajectory(info=env.th.traj.info, data=env.th.traj.data,
                                  obs_container=env.obs_container, transitions=expert_dataset)
            new_traj.save(expert_dataset_path)
        else:
            new_traj = Trajectory.load(expert_dataset_path)
            env.load_trajectory(new_traj)
            expert_dataset = env.create_dataset()

        agent_conf = AMPJax.init_agent_conf(env, config)
        agent_conf = agent_conf.add_expert_dataset(expert_dataset)

        mh = MetricsHandler(config, env) if config.experiment.validation.active else None

        train_fn = AMPJax.build_train_fn(env, agent_conf, mh=mh)
        train_fn = jax.jit(jax.vmap(train_fn)) if config.experiment.n_seeds > 1 else jax.jit(train_fn)

        rngs = [jax.random.PRNGKey(i) for i in range(config.experiment.n_seeds + 1)]
        rng, _rng = rngs[0], jnp.squeeze(jnp.vstack(rngs[1:]))
        out = train_fn(_rng)

        agent_state = out["agent_state"]
        save_path = AMPJax.save_agent(result_dir, agent_conf, agent_state)
        run.config.update({"agent_save_path": save_path})

        import time
        t_start = time.time()
        if not config.experiment.debug:
            training_metrics = out["training_metrics"]
            validation_metrics = out["validation_metrics"]

            training_metrics = jax.tree.map(lambda x: jnp.mean(jnp.atleast_2d(x), axis=0), training_metrics)
            validation_metrics = jax.tree.map(lambda x: jnp.mean(jnp.atleast_2d(x), axis=0), validation_metrics)

            for i in range(len(training_metrics.mean_episode_return)):
                run.log({"Mean Episode Return": training_metrics.mean_episode_return[i],
                         "Mean Episode Length": training_metrics.mean_episode_length[i],
                         "Discriminator/Output Policy": training_metrics.discriminator_output_policy[i],
                         "Discriminator/Output Expert": training_metrics.discriminator_output_expert[i]},
                        step=int(training_metrics.max_timestep[i]))

                if (i + 1) % config.experiment.validation_interval == 0 and config.experiment.validation.active:
                    run.log({"Validation Info/Mean Episode Return": validation_metrics.mean_episode_return[i],
                             "Validation Info/Mean Episode Length": validation_metrics.mean_episode_length[i]},
                            step=int(training_metrics.max_timestep[i]))

                    metrics_to_log = {}
                    for field in fields(validation_metrics):
                        attr = getattr(validation_metrics, field.name)
                        if isinstance(attr, QuantityContainer):
                            measure_name = field.name
                            for field_attr in fields(attr):
                                attr_name = field_attr.name
                                attr_value = getattr(attr, attr_name)
                                if attr_value.size > 0:
                                    metrics_to_log[f"Validation Measures/{measure_name}/{attr_name}"] = attr_value[i]

                    run.log(metrics_to_log, step=int(training_metrics.max_timestep[i]))

        print(f"Time taken to log metrics: {time.time() - t_start}s")

        AMPJax.play_policy(env, agent_conf, agent_state, deterministic=True, n_steps=1000, n_envs=20, record=True,
                           train_state_seed=0)
        video_file = env.video_file_path
        run.log({"Agent Video": wandb.Video(video_file)})

        wandb.finish()

    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise


if __name__ == "__main__":
    experiment()

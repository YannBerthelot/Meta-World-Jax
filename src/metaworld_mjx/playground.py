"""Meta-World tasks as a mujoco_playground environment (the ``playground`` extra).

Playground's wrappers (time limit, auto-reset, vectorisation) and the
libraries built on them, such as Brax's training and Ajax, take an MjxEnv.
PlaygroundTask presents the tasks of one Meta-World environment (a
benchmark's goals, such as ``MT1("reach-v3").train_tasks``) as one, the way
Meta-World's Gymnasium environment ``"Meta-World/MT1"`` presents them:

* every episode starts on a task drawn uniformly from the set, as Meta-World's
  RandomTaskSelectWrapper draws one at each reset;
* an episode never terminates: the time limit of the wrapper holding the
  environment, set to ``episode_length`` (Meta-World's 500 steps), truncates
  it, as Meta-World's TimeLimit does;
* the reward is the task's, and ``metrics`` hold Meta-World's ``info``:
  ``success`` and the reward's terms.

An episode's state is also in ``info`` (its goal, model and previous
observation), so an auto-reset must call ``reset`` (Ajax's does, with a key
per episode). Playground's own, in ``wrap_for_brax_training``, puts back only
the first state's data and observation: every episode would keep the first
one's goal.

    import ajax
    from metaworld_mjx import MT1
    from metaworld_mjx.playground import PlaygroundTask

    agent = ajax.SAC(PlaygroundTask(MT1("reach-v3", seed=0).train_tasks))

Several seeds can train in one program (Ajax's ``train(seed=[...])``) when each
keeps its own goals, as ``MT1(task, seed)`` gives each its own 50:
``PlaygroundTask.of_seeds({seed: goals})`` holds every seed's goals, and Ajax's
``for_seed`` hook, called with the member's (traced) seed, picks the seed's.
"""

import copy
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env as playground

from metaworld_mjx import mjx_env
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
from metaworld_mjx.mt_benchmarks import Task, make_env_for_task

# A reset moves bodies and sites of the model, which Playground's State does
# not hold: info carries the episode's model, as its arrays.
MODEL = "model"
# The episode's task, its index in the set.
TASK = "task_index"


class PlaygroundTask(playground.MjxEnv):
    def __init__(self, tasks: Sequence[Task], config: SawyerXYZConfig | None = None):
        kinds = {(task.env_name, task.partially_observable) for task in tasks}
        if len(kinds) != 1:
            raise ValueError(
                "PlaygroundTask takes tasks of one environment and one"
                f" observability; these are of {sorted(kinds)}."
            )
        # Not "env": wrapper walkers (Ajax's) would take it for a wrapped env.
        self.sawyer = make_env_for_task(tasks[0], config)
        self.rand_vecs = jnp.asarray(np.stack([t.rand_vec for t in tasks]), jnp.float32)
        self._model = jax.tree.structure(self.sawyer.mjx_model)
        # Set by of_seeds: every seed's goals, and the row of this copy's seed.
        self._seeds = self._goals = self._row = None
        super().__init__(
            config_dict.create(
                ctrl_dt=self.sawyer.dt,
                sim_dt=self.sawyer.config.sim_dt,
                episode_length=self.sawyer.config.max_path_length,
                impl=self.sawyer.config.impl,
            )
        )

    @classmethod
    def of_seeds(
        cls,
        tasks_by_seed: Mapping[int, Sequence[Task]],
        config: SawyerXYZConfig | None = None,
    ) -> "PlaygroundTask":
        """An environment whose goals depend on the seed it trains for: seed
        ``s`` draws from ``tasks_by_seed[s]``. Ajax calls ``for_seed`` with a
        traced seed, so the goals of every seed are tabled here, in Python."""
        seeds = list(tasks_by_seed)
        task = cls(tasks_by_seed[seeds[0]], config)
        task._seeds = jnp.asarray(seeds, jnp.int32)
        task._goals = jnp.asarray(
            np.stack([[t.rand_vec for t in tasks_by_seed[s]] for s in seeds]),
            jnp.float32,
        )
        task._row = jnp.zeros((), jnp.int32)
        return task

    def for_seed(self, seed) -> "PlaygroundTask":
        """A copy drawing the goals of ``seed`` (a traced int32 scalar); this
        environment itself when it holds one set of goals."""
        if self._goals is None:
            return self
        task = copy.copy(self)
        task._row = jnp.argmax(self._seeds == seed)
        return task

    @property
    def episode_length(self) -> int:
        return self.sawyer.config.max_path_length

    def reset(self, rng: jax.Array) -> playground.State:
        rng, draw = jax.random.split(rng)
        goals = self.rand_vecs if self._goals is None else self._goals[self._row]
        index = jax.random.randint(draw, (), 0, goals.shape[0])
        state = self.sawyer.reset(rng, rand_vec=goals[index])
        info = {**state.info, MODEL: jax.tree.leaves(state.model), TASK: index}
        done = jnp.zeros((), jnp.float32)
        return playground.State(
            state.data, state.obs, state.reward, done, state.metrics, info
        )

    def step(self, state: playground.State, action: jax.Array) -> playground.State:
        info = dict(state.info)
        leaves = info.pop(MODEL)
        stepped = self.sawyer.step(
            mjx_env.State(
                model=jax.tree.unflatten(self._model, leaves),
                data=state.data,
                obs=state.obs,
                reward=state.reward,
                truncated=jnp.zeros((), jnp.float32),
                terminated=jnp.zeros((), jnp.float32),
                metrics=state.metrics,
                info=info,
            ),
            action,
        )
        info = {**stepped.info, MODEL: leaves}
        done = jnp.zeros_like(state.done)  # never: the time limit truncates
        return playground.State(
            stepped.data, stepped.obs, stepped.reward, done, stepped.metrics, info
        )

    @property
    def xml_path(self) -> str:
        return str(self.sawyer.xml_path)

    @property
    def action_size(self) -> int:
        return self.sawyer.action_size

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self.sawyer.mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self.sawyer.mjx_model

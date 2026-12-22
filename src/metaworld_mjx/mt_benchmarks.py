"""MetaWorld-style benchmarks for metaworld_mjx."""

from __future__ import annotations

import abc
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from metaworld_mjx import mjx_env
from metaworld_mjx.env_dict import ENV_CLS_MAP, make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig, SawyerXYZEnv

EnvDict = OrderedDict[str, type[SawyerXYZEnv]]
TaskSelect = Literal["random", "pseudorandom"]

# MuJoCo Warp gives all the worlds stepped at once one buffer of naconmax contact
# slots, candidate pairs included, and a step that overflows it raises
# (mjx_env.stop_if_overflowed). tools/warp_room.py, 8 worlds, after the
# multi-point patch (docs/data/warp-room-cpu-6cf28ef.jsonl, all 50 tasks) and
# the GJK fixes (warp-room-cpu-64b82b2.jsonl, the 12 busiest): under Meta-World's
# expert the most one world held is 64 (button-press-v3), the most a batch held
# 56.6 a world (button-press-v3); random actions held at most 38 (sweep-into-v3).
# 96 a lane is 1.5 times the first. On Warp's CPU backend a step's time grows
# with naconmax, as its narrowphase kernels are launched over every slot.
_NACONMAX_PER_LANE = 96

_N_GOALS = 50


def vector_env_naconmax(num_envs: int, base: int = 2000) -> int:
    """Contact-array size for batched ``VectorEnv`` rollouts."""
    if num_envs <= 1:
        return base
    return max(base, num_envs * _NACONMAX_PER_LANE)


_MT_OVERRIDE = {"partially_observable": False}
_ML_OVERRIDE = {"partially_observable": True}

MT10_ENV_NAMES = (
    "reach-v3",
    "push-v3",
    "pick-place-v3",
    "door-open-v3",
    "drawer-open-v3",
    "drawer-close-v3",
    "button-press-topdown-v3",
    "peg-insert-side-v3",
    "window-open-v3",
    "window-close-v3",
)

MT25_ENV_NAMES = MT10_ENV_NAMES + (
    "coffee-pull-v3",
    "pick-out-of-hole-v3",
    "disassemble-v3",
    "pick-place-wall-v3",
    "basketball-v3",
    "stick-pull-v3",
    "button-press-wall-v3",
    "faucet-open-v3",
    "door-lock-v3",
    "lever-pull-v3",
    "sweep-into-v3",
    "faucet-close-v3",
    "coffee-button-v3",
    "button-press-topdown-wall-v3",
    "dial-turn-v3",
)

# Meta-World's ALL_V3_ENVIRONMENTS (env_dict.py:217), MT50's order and so its
# environments' and one-hot ids'; its ENV_CLS_MAP, and this port's, list the
# same tasks in another order.
MT50_ENV_NAMES = (
    "assembly-v3",
    "basketball-v3",
    "bin-picking-v3",
    "box-close-v3",
    "button-press-topdown-v3",
    "button-press-topdown-wall-v3",
    "button-press-v3",
    "button-press-wall-v3",
    "coffee-button-v3",
    "coffee-pull-v3",
    "coffee-push-v3",
    "dial-turn-v3",
    "disassemble-v3",
    "door-close-v3",
    "door-lock-v3",
    "door-open-v3",
    "door-unlock-v3",
    "hand-insert-v3",
    "drawer-close-v3",
    "drawer-open-v3",
    "faucet-open-v3",
    "faucet-close-v3",
    "hammer-v3",
    "handle-press-side-v3",
    "handle-press-v3",
    "handle-pull-side-v3",
    "handle-pull-v3",
    "lever-pull-v3",
    "pick-place-wall-v3",
    "pick-out-of-hole-v3",
    "pick-place-v3",
    "plate-slide-v3",
    "plate-slide-side-v3",
    "plate-slide-back-v3",
    "plate-slide-back-side-v3",
    "peg-insert-side-v3",
    "peg-unplug-side-v3",
    "soccer-v3",
    "stick-push-v3",
    "stick-pull-v3",
    "push-v3",
    "push-wall-v3",
    "push-back-v3",
    "reach-v3",
    "reach-wall-v3",
    "shelf-place-v3",
    "sweep-into-v3",
    "sweep-v3",
    "window-open-v3",
    "window-close-v3",
)

ML10_TRAIN_ENV_NAMES = (
    "reach-v3",
    "push-v3",
    "pick-place-v3",
    "door-open-v3",
    "drawer-close-v3",
    "button-press-topdown-v3",
    "peg-insert-side-v3",
    "window-open-v3",
    "sweep-v3",
    "basketball-v3",
)

ML10_TEST_ENV_NAMES = (
    "drawer-open-v3",
    "door-close-v3",
    "shelf-place-v3",
    "sweep-into-v3",
    "lever-pull-v3",
)

ML25_TRAIN_ENV_NAMES = MT25_ENV_NAMES

ML25_TEST_ENV_NAMES = (
    "basketball-v3",
    "door-close-v3",
    "shelf-place-v3",
    "sweep-v3",
    "button-press-v3",
)

ML45_TRAIN_ENV_NAMES = (
    "assembly-v3",
    "basketball-v3",
    "button-press-topdown-v3",
    "button-press-topdown-wall-v3",
    "button-press-v3",
    "button-press-wall-v3",
    "coffee-button-v3",
    "coffee-pull-v3",
    "coffee-push-v3",
    "dial-turn-v3",
    "disassemble-v3",
    "door-close-v3",
    "door-open-v3",
    "drawer-close-v3",
    "drawer-open-v3",
    "faucet-open-v3",
    "faucet-close-v3",
    "hammer-v3",
    "handle-press-side-v3",
    "handle-press-v3",
    "handle-pull-side-v3",
    "handle-pull-v3",
    "lever-pull-v3",
    "pick-place-wall-v3",
    "pick-out-of-hole-v3",
    "push-back-v3",
    "pick-place-v3",
    "plate-slide-v3",
    "plate-slide-side-v3",
    "plate-slide-back-v3",
    "plate-slide-back-side-v3",
    "peg-insert-side-v3",
    "peg-unplug-side-v3",
    "soccer-v3",
    "stick-push-v3",
    "stick-pull-v3",
    "push-wall-v3",
    "push-v3",
    "reach-wall-v3",
    "reach-v3",
    "shelf-place-v3",
    "sweep-into-v3",
    "sweep-v3",
    "window-open-v3",
    "window-close-v3",
)

ML45_TEST_ENV_NAMES = (
    "bin-picking-v3",
    "box-close-v3",
    "hand-insert-v3",
    "door-lock-v3",
    "door-unlock-v3",
)


@dataclass(frozen=True)
class Task:
    """A single MDP instance: env name, frozen reset vector, and observation mode."""

    env_name: str
    rand_vec: np.ndarray
    partially_observable: bool


class Benchmark(abc.ABC):
    """Collection of environment classes and pre-generated tasks."""

    _train_classes: EnvDict
    _test_classes: EnvDict
    _train_tasks: list[Task]
    _test_tasks: list[Task]

    @property
    def train_classes(self) -> EnvDict:
        return self._train_classes

    @property
    def test_classes(self) -> EnvDict:
        return self._test_classes

    @property
    def train_tasks(self) -> list[Task]:
        return self._train_tasks

    @property
    def test_tasks(self) -> list[Task]:
        return self._test_tasks


def _env_dict(env_names: Sequence[str]) -> EnvDict:
    return OrderedDict((name, ENV_CLS_MAP[name]) for name in env_names)


def _config_for_task(
    task: Task,
    config: SawyerXYZConfig | None = None,
    **config_overrides,
) -> SawyerXYZConfig:
    if config is None:
        return SawyerXYZConfig(
            partially_observable=task.partially_observable,
            **config_overrides,
        )
    return replace(
        config,
        partially_observable=task.partially_observable,
        **config_overrides,
    )


def make_env_for_task(
    task: Task,
    config: SawyerXYZConfig | None = None,
    **config_overrides,
) -> SawyerXYZEnv:
    """Construct an environment configured for a benchmark task."""
    return make(
        task.env_name, config=_config_for_task(task, config, **config_overrides)
    )


def reset_for_task(
    env: SawyerXYZEnv,
    rng: jax.Array,
    task: Task,
) -> mjx_env.State:
    """Reset ``env`` with the task's frozen ``rand_vec``."""
    return env.reset(rng, rand_vec=jnp.asarray(task.rand_vec))


def tasks_for_env(tasks: Sequence[Task], env_name: str) -> list[Task]:
    """Filter a task list to one environment name."""
    return [task for task in tasks if task.env_name == env_name]


def _draw_rand_vecs(env: SawyerXYZEnv, key: jax.Array, n: int) -> np.ndarray:
    def draw(key):
        """Reproduce ``reset()``'s ``rand_vec`` without running physics."""
        _, reset_rng, vec_rng = jax.random.split(key, 3)
        reset_state = env.sample_reset_state(reset_rng)
        return env._sample_rand_vec(vec_rng, reset_state.get("rand_vec"))

    keys = jax.random.split(key, n)
    return np.asarray(jax.jit(jax.vmap(draw))(keys), dtype=np.float64)


def sample_rand_vecs(
    env_name: str,
    n: int,
    key: jax.Array,
    config: SawyerXYZConfig | None = None,
) -> np.ndarray:
    """``n`` reset vectors drawn as an unfrozen ``reset`` draws them.

    The benchmarks draw their goals this way, then refuse a set with repeats
    (Meta-World's ``_make_tasks``); here repeats are kept, as many draws of a
    one-entry reset space in float32 are bound to repeat.
    """
    return _draw_rand_vecs(make(env_name, config=config), key, n)


def _make_tasks(
    env_names: Sequence[str],
    *,
    partially_observable: bool,
    seed: int | None = None,
    n_goals: int = _N_GOALS,
    config: SawyerXYZConfig | None = None,
) -> list[Task]:
    """Sample ``n_goals`` unique reset vectors per environment."""
    rng = jax.random.PRNGKey(0 if seed is None else seed)
    base_config = replace(
        config or SawyerXYZConfig(),
        partially_observable=partially_observable,
    )

    tasks: list[Task] = []
    for env_name in env_names:
        env = make(env_name, config=base_config)
        rng, batch_rng = jax.random.split(rng)
        rand_vecs = _draw_rand_vecs(env, batch_rng, n_goals)

        unique_task_rand_vecs = np.unique(rand_vecs, axis=0)
        if unique_task_rand_vecs.shape[0] != n_goals:
            raise ValueError(
                f"Only generated {unique_task_rand_vecs.shape[0]} unique goals for "
                f"{env_name}, expected {n_goals}"
            )

        for rand_vec in rand_vecs:
            tasks.append(
                Task(
                    env_name=env_name,
                    rand_vec=rand_vec,
                    partially_observable=partially_observable,
                )
            )
    return tasks


def rand_vecs_for_env(tasks: Sequence[Task], env_name: str) -> jax.Array:
    """Stack the reset vectors of all tasks belonging to ``env_name``."""
    vecs = [task.rand_vec for task in tasks if task.env_name == env_name]
    if not vecs:
        raise ValueError(f"No tasks found for environment '{env_name}'")
    return jnp.asarray(np.stack(vecs), dtype=jnp.float32)


class VectorEnv:
    """Batched, JAX-native environment over a pool of tasks (one MuJoCo model).

    The model is loaded once. ``reset`` assigns one task (``rand_vec``) per lane
    and ``step`` is vmapped across lanes with functional, on-device autoreset,
    as Meta-World 3.1.2's task wrappers reset (wrappers.py):

    - ``task_select="random"`` (``RandomTaskSelectWrapper``, whose
      ``sample_tasks_on_reset`` is on): a done lane restarts on a task drawn
      uniformly from the pool, every time.
    - ``task_select="pseudorandom"`` (``PseudoRandomTaskSelectWrapper``, off):
      a done lane restarts on its task; tasks change only at ``reset``.

    Every task's reset is computed once, at ``reset``, and a done lane is set
    to its next task's (Meta-World's reset is deterministic given the task's
    frozen ``rand_vec``). With ``rand_vecs=None`` every ``reset`` samples a
    fresh ``rand_vec`` per lane instead (Continual World's
    ``random_init_all``), a done lane restarts from its own episode's start,
    and ``task_idx`` is ``-1``.

    As Gymnasium's vector environments in ``SAME_STEP`` mode (Meta-World's
    default), a done lane returns its restart's observation, with the step's
    reward and flags; the observation that ended its episode is in
    ``info["final_obs"]``, where ``info["_final_obs"]`` is true (elsewhere it
    is the returned observation). Gymnasium also moves a done lane's step info
    to ``info["final_info"]``; here ``metrics`` keep the step's values on every
    lane.
    """

    def __init__(
        self,
        env_name: str,
        rand_vecs: jax.Array | None,
        num_envs: int,
        config: SawyerXYZConfig | None = None,
        *,
        partially_observable: bool = False,
        task_select: TaskSelect = "random",
        terminate_on_success: bool = False,
        autoreset: bool = True,
        seed: int | None = None,
        **config_overrides,
    ):
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.env_name = env_name
        self.num_envs = num_envs
        self.partially_observable = partially_observable
        self.task_select = task_select
        self.terminate_on_success = terminate_on_success
        self.autoreset = autoreset

        self.rand_vecs = (
            None if rand_vecs is None else jnp.asarray(rand_vecs, dtype=jnp.float32)
        )
        self.n_tasks = 0 if self.rand_vecs is None else int(self.rand_vecs.shape[0])
        self.sample_tasks_on_reset = task_select == "random" and self.n_tasks > 0

        self._config = (
            replace(
                config, partially_observable=partially_observable, **config_overrides
            )
            if config is not None
            else SawyerXYZConfig(
                partially_observable=partially_observable, **config_overrides
            )
        )
        # The task resets are computed together, as many worlds as tasks.
        worlds = max(num_envs, self.n_tasks)
        scaled_naconmax = vector_env_naconmax(worlds, self._config.naconmax)
        if scaled_naconmax != self._config.naconmax:
            self._config = replace(self._config, naconmax=scaled_naconmax)
        self.env = make(env_name, config=self._config)

        # Static task ordering for pseudorandom (cycling) selection.
        order = np.arange(self.n_tasks)
        if seed is not None:
            np.random.default_rng(seed).shuffle(order)
        self._task_order = jnp.asarray(order)

        self._reset_jit = jax.jit(self._reset_impl)
        self._step_jit = jax.jit(self._step_impl)

    def _select_task_indices(self, key: jax.Array, start: jax.Array) -> jax.Array:
        if self.task_select == "pseudorandom":
            idx = (start + jnp.arange(self.num_envs)) % self.n_tasks
            return self._task_order[idx]
        return jax.random.randint(key, (self.num_envs,), 0, self.n_tasks)

    def _reset_task(self, key: jax.Array, rand_vec: jax.Array) -> mjx_env.State:
        return self.env.reset(key, rand_vec=rand_vec)

    def _one_lane(self) -> mjx_env.State:
        """The shapes of one lane's state, from an unbatched reset."""
        key = jax.random.key(0)
        if self.rand_vecs is None:
            return jax.eval_shape(self.env.reset, key)
        return jax.eval_shape(self._reset_task, key, self.rand_vecs[0])

    def _reset_impl(self, key: jax.Array, start: jax.Array) -> mjx_env.State:
        key, idx_key, starts_key, draw_key = jax.random.split(key, 4)
        keys = jax.random.split(key, self.num_envs)
        if self.rand_vecs is None:
            task_idx = jnp.full((self.num_envs,), -1, dtype=jnp.int32)
            state = jax.vmap(self.env.reset)(keys)
            starts = state
        else:
            task_idx = self._select_task_indices(idx_key, start)
            rvs = self.rand_vecs[task_idx]
            state = jax.vmap(self._reset_task)(keys, rvs)
            starts_keys = jax.random.split(starts_key, self.n_tasks)
            starts = jax.vmap(self._reset_task)(starts_keys, self.rand_vecs)

        info = dict(state.info)
        info["task_idx"] = task_idx
        info["task_key"] = jax.random.split(draw_key, self.num_envs)
        info["final_obs"] = state.obs
        info["_final_obs"] = jnp.zeros((self.num_envs,), dtype=bool)
        info["starts"] = {
            "model": starts.model,
            "data": starts.data,
            "obs": starts.obs,
            "info": starts.info,
        }
        return state.replace(info=info)

    def _maybe_terminate_on_success(self, state: mjx_env.State) -> mjx_env.State:
        if not self.terminate_on_success:
            return state
        success = state.metrics.get("success", jnp.zeros((self.num_envs,)))
        terminated = jnp.where(success >= 1.0, 1.0, 0.0).astype(jnp.float32)
        return state.replace(terminated=jnp.maximum(state.terminated, terminated))

    def _next_starts(self, info: dict, done: jax.Array) -> tuple[jax.Array, dict]:
        """Which start each lane takes if done, and the lane info that draws it."""
        if self.rand_vecs is None:
            return jnp.arange(self.num_envs), {}
        if not self.sample_tasks_on_reset:
            return info["task_idx"], {}
        keys = jax.vmap(jax.random.split)(info["task_key"])
        # Meta-World: np_random.choice(len(self.tasks)), uniform with replacement.
        draw = jax.vmap(lambda k: jax.random.randint(k, (), 0, self.n_tasks))
        task_idx = jnp.where(done, draw(keys[:, 1]), info["task_idx"])
        task_idx = task_idx.astype(jnp.int32)
        return task_idx, {"task_idx": task_idx, "task_key": keys[:, 0]}

    def _step_impl(self, state: mjx_env.State, actions: jax.Array) -> mjx_env.State:
        info = dict(state.info)
        starts = info.pop("starts")
        nxt = jax.vmap(self.env.step)(state.replace(info=info), actions)
        nxt = self._maybe_terminate_on_success(nxt)
        done = (nxt.truncated + nxt.terminated) > 0
        # Gymnasium's SAME_STEP autoreset (sync_vector_env.py:318-334).
        final = {"final_obs": nxt.obs, "_final_obs": done, "starts": starts}
        nxt = nxt.replace(info={**nxt.info, **final})
        if not self.autoreset:
            return nxt
        index, drawn = self._next_starts(nxt.info, done)
        n_starts = starts["obs"].shape[0]

        one = self._one_lane()

        def restart(start, current, lane):
            # A leaf has a lane axis when vmap put one in front of a lane's
            # shape. MuJoCo Warp's contact buffer and its counters have none
            # (one buffer for all lanes, recomputed by the next step's
            # forward pass), though a counter's leading 1 equals num_envs
            # with one lane: they are left as they are.
            if current.shape != (self.num_envs, *lane.shape):
                return current
            assert start.shape[0] == n_starts, start.shape
            d = done.reshape((self.num_envs,) + (1,) * (jnp.ndim(current) - 1))
            return jnp.where(d, start[index], current)

        # A done lane takes its next task's whole reset: the model (bodies
        # placed per task), the data, the observation and the reset's info
        # (goal, object start, and per-episode state such as bin-picking's
        # target_to_obj_init, which Meta-World clears in reset_model).
        # A lane keeps its own key ("rng"), typed or raw.
        names = [name for name in starts["info"] if name != "rng"]
        start_info = jax.tree_util.tree_map(
            restart,
            {name: starts["info"][name] for name in names},
            {name: nxt.info[name] for name in names},
            {name: one.info[name] for name in names},
        )
        info = {**nxt.info, **start_info, **drawn}
        return nxt.replace(
            model=jax.tree_util.tree_map(
                restart, starts["model"], nxt.model, one.model
            ),
            data=jax.tree_util.tree_map(restart, starts["data"], nxt.data, one.data),
            obs=restart(starts["obs"], nxt.obs, one.obs),
            info=info,
        )

    def reset(self, key: jax.Array, start: int = 0) -> mjx_env.State:
        """Reset all lanes; ``obs`` has shape ``(num_envs, obs_dim)``."""
        return self._reset_jit(key, jnp.asarray(start, dtype=jnp.int32))

    def step(self, state: mjx_env.State, actions: jax.Array) -> mjx_env.State:
        """Vmapped step with functional autoreset for done lanes."""
        return self._step_jit(state, actions)


def rollout(
    venv: VectorEnv,
    state: mjx_env.State,
    policy,
    key: jax.Array,
    num_steps: int,
) -> tuple[mjx_env.State, dict[str, jax.Array]]:
    """Scan ``num_steps`` of ``venv`` on-device.

    ``policy(obs, key) -> actions`` of shape ``(num_envs, action_dim)``.
    Returns the final state and stacked per-step ``reward``/``done``.
    """

    def body(carry, step_key):
        state = carry
        actions = policy(state.obs, step_key)
        state = venv._step_impl(state, actions)
        done = (state.truncated + state.terminated) > 0
        return state, {"reward": state.reward, "done": done}

    keys = jax.random.split(key, num_steps)
    return jax.lax.scan(body, state, keys)


class MT1(Benchmark):
    """Single-environment multi-task benchmark with observable goals."""

    ENV_NAMES = MT50_ENV_NAMES

    def __init__(
        self,
        env_name: str,
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        if env_name not in ENV_CLS_MAP:
            raise ValueError(f"{env_name} is not a V3 environment")
        env_dict = _env_dict([env_name])
        self._train_classes = env_dict
        self._test_classes = env_dict
        self._train_tasks = _make_tasks(
            [env_name],
            partially_observable=_MT_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        self._test_tasks = []


class MT10(Benchmark):
    """Ten-task multi-task benchmark with observable goals."""

    def __init__(
        self,
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        self._train_classes = _env_dict(MT10_ENV_NAMES)
        self._test_classes = OrderedDict()
        self._train_tasks = _make_tasks(
            MT10_ENV_NAMES,
            partially_observable=_MT_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        self._test_tasks = []


class MT25(Benchmark):
    """Twenty-five-task multi-task benchmark with observable goals."""

    def __init__(
        self,
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        self._train_classes = _env_dict(MT25_ENV_NAMES)
        self._test_classes = OrderedDict()
        self._train_tasks = _make_tasks(
            MT25_ENV_NAMES,
            partially_observable=_MT_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        self._test_tasks = []


class MT50(Benchmark):
    """Full fifty-task multi-task benchmark with observable goals."""

    def __init__(
        self,
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        self._train_classes = _env_dict(MT50_ENV_NAMES)
        self._test_classes = OrderedDict()
        self._train_tasks = _make_tasks(
            MT50_ENV_NAMES,
            partially_observable=_MT_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        self._test_tasks = []


class ML1(Benchmark):
    """Single-environment meta-learning benchmark with hidden goals."""

    ENV_NAMES = MT50_ENV_NAMES

    def __init__(
        self,
        env_name: str,
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        if env_name not in ENV_CLS_MAP:
            raise ValueError(f"{env_name} is not a V3 environment")
        env_dict = _env_dict([env_name])
        self._train_classes = env_dict
        self._test_classes = env_dict
        self._train_tasks = _make_tasks(
            [env_name],
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        # Meta-World draws the test goals with seed + 1, so they are not the
        # train goals; _make_tasks draws seed None as seed 0, so test with 1.
        test_seed = (0 if seed is None else seed) + 1
        self._test_tasks = _make_tasks(
            [env_name],
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=test_seed,
            n_goals=n_goals,
            config=config,
        )


class ML10(Benchmark):
    """Ten train / five test meta-learning benchmark."""

    def __init__(
        self,
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        self._train_classes = _env_dict(ML10_TRAIN_ENV_NAMES)
        self._test_classes = _env_dict(ML10_TEST_ENV_NAMES)
        self._train_tasks = _make_tasks(
            ML10_TRAIN_ENV_NAMES,
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        self._test_tasks = _make_tasks(
            ML10_TEST_ENV_NAMES,
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )


class ML25(Benchmark):
    """Twenty-five train / five test meta-learning benchmark."""

    def __init__(
        self,
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        self._train_classes = _env_dict(ML25_TRAIN_ENV_NAMES)
        self._test_classes = _env_dict(ML25_TEST_ENV_NAMES)
        self._train_tasks = _make_tasks(
            ML25_TRAIN_ENV_NAMES,
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        self._test_tasks = _make_tasks(
            ML25_TEST_ENV_NAMES,
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )


class ML45(Benchmark):
    """Forty-five train / five test meta-learning benchmark."""

    def __init__(
        self,
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        self._train_classes = _env_dict(ML45_TRAIN_ENV_NAMES)
        self._test_classes = _env_dict(ML45_TEST_ENV_NAMES)
        self._train_tasks = _make_tasks(
            ML45_TRAIN_ENV_NAMES,
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        self._test_tasks = _make_tasks(
            ML45_TEST_ENV_NAMES,
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )


class CustomML(Benchmark):
    """Custom train/test meta-learning split."""

    def __init__(
        self,
        train_envs: Sequence[str],
        test_envs: Sequence[str],
        seed: int | None = None,
        *,
        n_goals: int = _N_GOALS,
        config: SawyerXYZConfig | None = None,
    ):
        if set(train_envs).intersection(test_envs):
            raise ValueError("The test tasks cannot contain any of the train tasks.")
        self._train_classes = _env_dict(train_envs)
        self._test_classes = _env_dict(test_envs)
        self._train_tasks = _make_tasks(
            train_envs,
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )
        self._test_tasks = _make_tasks(
            test_envs,
            partially_observable=_ML_OVERRIDE["partially_observable"],
            seed=seed,
            n_goals=n_goals,
            config=config,
        )


def _vector_envs_from_tasks(
    classes: EnvDict,
    tasks: Sequence[Task],
    *,
    num_envs: int,
    partially_observable: bool,
    config: SawyerXYZConfig | None,
    task_select: TaskSelect,
    terminate_on_success: bool,
    autoreset: bool,
    seed: int | None,
    **config_overrides,
) -> OrderedDict[str, VectorEnv]:
    envs: OrderedDict[str, VectorEnv] = OrderedDict()
    for env_name in classes:
        envs[env_name] = VectorEnv(
            env_name,
            rand_vecs_for_env(tasks, env_name),
            num_envs,
            config=config,
            partially_observable=partially_observable,
            task_select=task_select,
            terminate_on_success=terminate_on_success,
            autoreset=autoreset,
            seed=seed,
            **config_overrides,
        )
    return envs


def make_mt_envs(
    name: str,
    seed: int | None = None,
    *,
    num_envs: int = 1,
    config: SawyerXYZConfig | None = None,
    task_select: TaskSelect = "random",
    terminate_on_success: bool = False,
    autoreset: bool = True,
    **config_overrides,
) -> VectorEnv | OrderedDict[str, VectorEnv]:
    """Build MT benchmark environments (observable goals).

    For a single task name (e.g. ``"reach-v3"``), returns one batched
    ``VectorEnv`` with ``num_envs`` lanes. For ``"MT10"``/``"MT25"``/``"MT50"``,
    returns an ``OrderedDict`` mapping each task name to its ``VectorEnv``.
    """
    po = _MT_OVERRIDE["partially_observable"]
    if name in ENV_CLS_MAP:
        benchmark = MT1(name, seed=seed, config=config)
        return VectorEnv(
            name,
            rand_vecs_for_env(benchmark.train_tasks, name),
            num_envs,
            config=config,
            partially_observable=po,
            task_select=task_select,
            terminate_on_success=terminate_on_success,
            autoreset=autoreset,
            seed=seed,
            **config_overrides,
        )
    if name == "MT10":
        benchmark = MT10(seed=seed, config=config)
    elif name == "MT25":
        benchmark = MT25(seed=seed, config=config)
    elif name == "MT50":
        benchmark = MT50(seed=seed, config=config)
    else:
        raise ValueError(
            "Invalid MT env name. Must be a V3 task name, 'MT10', 'MT25', or 'MT50'."
        )
    return _vector_envs_from_tasks(
        benchmark.train_classes,
        benchmark.train_tasks,
        num_envs=num_envs,
        partially_observable=po,
        config=config,
        task_select=task_select,
        terminate_on_success=terminate_on_success,
        autoreset=autoreset,
        seed=seed,
        **config_overrides,
    )


def make_ml_envs(
    name: str,
    seed: int | None = None,
    *,
    split: Literal["train", "test"] = "train",
    num_envs: int = 1,
    config: SawyerXYZConfig | None = None,
    task_select: TaskSelect = "random",
    terminate_on_success: bool = False,
    autoreset: bool = True,
    **config_overrides,
) -> VectorEnv | OrderedDict[str, VectorEnv]:
    """Build ML benchmark environments (hidden goals) for a train/test split."""
    po = _ML_OVERRIDE["partially_observable"]
    if name in ENV_CLS_MAP:
        benchmark = ML1(name, seed=seed, config=config)
    elif name == "ML10":
        benchmark = ML10(seed=seed, config=config)
    elif name == "ML25":
        benchmark = ML25(seed=seed, config=config)
    elif name == "ML45":
        benchmark = ML45(seed=seed, config=config)
    else:
        raise ValueError(
            "Invalid ML env name. Must be a V3 task name, 'ML10', 'ML25', or 'ML45'."
        )

    tasks = benchmark.train_tasks if split == "train" else benchmark.test_tasks
    if name in ENV_CLS_MAP:
        return VectorEnv(
            name,
            rand_vecs_for_env(tasks, name),
            num_envs,
            config=config,
            partially_observable=po,
            task_select=task_select,
            terminate_on_success=terminate_on_success,
            autoreset=autoreset,
            seed=seed,
            **config_overrides,
        )

    classes = benchmark.train_classes if split == "train" else benchmark.test_classes
    return _vector_envs_from_tasks(
        classes,
        tasks,
        num_envs=num_envs,
        partially_observable=po,
        config=config,
        task_select=task_select,
        terminate_on_success=terminate_on_success,
        autoreset=autoreset,
        seed=seed,
        **config_overrides,
    )


make_ml_envs_train = partial(
    make_ml_envs,
    terminate_on_success=False,
    task_select="pseudorandom",
    split="train",
)
make_ml_envs_test = partial(
    make_ml_envs,
    terminate_on_success=True,
    task_select="pseudorandom",
    split="test",
)

__all__ = [
    "ML1",
    "ML10",
    "ML25",
    "ML45",
    "MT1",
    "MT10",
    "MT25",
    "MT50",
    "Benchmark",
    "CustomML",
    "Task",
    "VectorEnv",
    "make_env_for_task",
    "make_ml_envs",
    "make_ml_envs_test",
    "make_ml_envs_train",
    "make_mt_envs",
    "rand_vecs_for_env",
    "reset_for_task",
    "rollout",
    "sample_rand_vecs",
    "tasks_for_env",
]

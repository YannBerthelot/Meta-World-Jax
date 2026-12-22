"""PlaygroundTask presents MT1's tasks as Meta-World's "Meta-World/MT1" does.

The contract, read in Meta-World 3.1.2 (metaworld/__init__.py,
wrappers.py, sawyer_xyz_env.py): every reset draws a goal from the
benchmark's 50 (RandomTaskSelectWrapper); episodes never terminate during
training and are truncated at 500 steps (TimeLimit, max_path_length); the
MT benchmarks observe the goal (partially_observable=False), in the last 3
of 39 observations. The dynamics are the task's own: a step of the adapter
is a step of the environment it wraps.
"""

import gymnasium
import jax
import jax.numpy as jnp
import metaworld  # noqa: F401 -- registers Meta-World/MT1
import numpy as np
import pytest

pytest.importorskip("mujoco_playground")
from brax.envs.wrappers import training

from metaworld_mjx import MT1, Task
from metaworld_mjx.playground import TASK, PlaygroundTask


def metaworld_mt1(name: str, seed: int) -> gymnasium.Env:
    return gymnasium.make("Meta-World/MT1", env_name=name, seed=seed)


@pytest.fixture(scope="module")
def reach():
    return PlaygroundTask(MT1("reach-v3", seed=0).train_tasks)


def test_reset_observes_what_metaworld_observes_for_the_same_goal(reach):
    reference = metaworld_mt1("reach-v3", seed=1)
    obs, _ = reference.reset()
    goal = reference.unwrapped._last_rand_vec
    task = PlaygroundTask([Task("reach-v3", goal, False)])
    state = jax.jit(task.reset)(jax.random.key(0))
    assert state.obs.shape == obs.shape == (39,)
    # The goal is observed, as on MT1: Meta-World's reach puts it in rand_vec[3:].
    np.testing.assert_allclose(obs[36:], goal[3:], atol=1e-12)
    np.testing.assert_allclose(state.obs, obs, atol=1e-3)


def test_each_reset_draws_one_of_the_tasks_goals(reach):
    keys = jax.random.split(jax.random.key(1), 16)
    states = jax.jit(jax.vmap(reach.reset))(keys)
    drawn = np.asarray(states.info[TASK])
    goals = np.asarray(reach.rand_vecs)[drawn, 3:]
    np.testing.assert_allclose(np.asarray(states.obs)[:, 36:], goals, atol=1e-6)
    # 16 uniform draws from 50 goals give about 14 distinct ones.
    assert len(set(drawn.tolist())) >= 8
    again = jax.jit(reach.reset)(keys[3])
    assert int(again.info[TASK]) == drawn[3]


def test_episodes_end_only_at_metaworlds_time_limit_as_truncations(reach):
    reference = metaworld_mt1("reach-v3", seed=0)
    reference.reset()
    ends = []
    while not ends:
        _, _, terminated, truncated, _ = reference.step(np.zeros(4))
        ends = [(terminated, truncated)] if terminated or truncated else []
    assert ends == [(False, True)]
    assert reach.episode_length == reference.unwrapped.curr_path_length == 500

    # The task never ends an episode itself: under the time limit Playground's
    # training wrapper and Ajax's put on it (3 steps here, to be quick), the
    # episode ends at the limit, as a truncation.
    env = training.EpisodeWrapper(reach, 3, action_repeat=1)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))

    def body(state, _):
        state = env.step(state, jnp.zeros(4))
        return state, (state.done, state.info["truncation"])

    _, ends = jax.jit(lambda s: jax.lax.scan(body, s, None, length=3))(state)
    np.testing.assert_array_equal(ends, [[0, 0, 1], [0, 0, 1]])


def test_a_step_is_the_wrapped_environments_step():
    # drawer-open's reset moves the drawer's body and sites: the step must
    # see the episode's model, not the one the environment was built with.
    tasks = MT1("drawer-open-v3", seed=0).train_tasks[:2]
    task = PlaygroundTask(tasks)
    key, action = jax.random.key(2), jnp.array([0.3, -0.5, 0.2, 1.0])
    state = jax.jit(task.reset)(key)
    rand_vec = task.rand_vecs[int(state.info[TASK])]
    own = jax.jit(task.sawyer.reset)(jax.random.split(key)[0], rand_vec)
    np.testing.assert_array_equal(state.obs, own.obs)
    for _ in range(3):
        state = jax.jit(task.step)(state, action)
        own = jax.jit(task.sawyer.step)(own, action)
    np.testing.assert_array_equal(state.obs, own.obs)
    assert float(state.reward) == float(own.reward)
    assert float(state.done) == 0.0


def metaworld_goal_obs(name: str, seed: int) -> np.ndarray:
    """What an episode on each of MT1(name, seed)'s 50 goals observes of its
    goal (reach puts rand_vec[3:] in the last 3 of 39 observations)."""
    import pickle

    tasks = metaworld.MT1(name, seed=seed).train_tasks
    return np.stack([pickle.loads(t.data)["rand_vec"][3:] for t in tasks])


def test_packed_seeds_each_draw_the_goals_of_their_own_mt1():
    from curves import metaworld_goals  # the tools/ scripts: see conftest

    seeds = [0, 3]
    task = PlaygroundTask.of_seeds({s: metaworld_goals("reach-v3", s) for s in seeds})
    keys = jax.random.split(jax.random.key(2), 12)

    @jax.jit
    def reset_for(seed):
        return jax.vmap(task.for_seed(seed).reset)(keys)

    for seed, other in [(0, 3), (3, 0)]:
        goals = metaworld_goal_obs("reach-v3", seed)
        observed = np.asarray(reset_for(jnp.int32(seed)).obs)[:, 36:]
        index = np.asarray(reset_for(jnp.int32(seed)).info[TASK])
        np.testing.assert_allclose(observed, goals[index], atol=1e-6)
        # The two seeds' 50 goals differ, so a seed on the other's would show.
        assert not np.allclose(goals, metaworld_goal_obs("reach-v3", other))


def test_a_task_without_a_seed_table_is_the_same_for_every_seed(reach):
    keys = jax.random.split(jax.random.key(4), 4)
    plain = jax.jit(jax.vmap(reach.reset))(keys)
    seeded = jax.jit(lambda s: jax.vmap(reach.for_seed(s).reset)(keys))(jnp.int32(7))
    np.testing.assert_array_equal(plain.obs, seeded.obs)

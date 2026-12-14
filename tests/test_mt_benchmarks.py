"""The benchmarks draw Meta-World's goals.

The oracle is Meta-World 3.0.0:

- ``_make_tasks`` (metaworld/__init__.py) draws each task's reset vectors by
  resetting the environment unfrozen: uniform on its ``_random_reset_space``
  (sawyer_xyz_env.py, ``_get_state_rand_vec``), drawn again by
  ``reset_model``'s rejection loop until accepted (e.g. sawyer_reach_v3.py:127).
  The port draws with its own JAX generator, so a seed gives Meta-World's
  distribution, not its vectors. Every vector must lie in the reset space and
  be one Meta-World's own loop accepts.
- ML1 draws its test goals with ``seed + 1``: other goals than its train goals.
"""

import numpy as np
import pytest

from metaworld_mjx import mt_benchmarks as mb

#: One task per way the port draws a reset vector, so that each sampler and
#: each of Meta-World's rejection rules is met in the default run.
SAMPLERS = [
    "reach-v3",  # object and goal, redrawn while closer than 0.15
    "push-back-v3",  # push's sampler, shared by push-wall
    "box-close-v3",  # redrawn while closer than 0.25
    "stick-push-v3",  # redrawn while closer than 0.1, shared by stick-pull
    "assembly-v3",  # its own loop
    "sweep-into-v3",  # Meta-World compares the object with the fixed goal
    "coffee-push-v3",  # the coffee tasks' sampler
    "hammer-v3",  # uniform, no loop
    "door-open-v3",  # object only, three entries
]

#: The port's bounds are Meta-World's float64 literals rounded to float32, so
#: a draw may pass a bound by half a float32 ulp: under 6e-8 for |x| <= 1.5.
BOUND_TOLERANCE = 1e-7


def metaworld_env(task: str, seed: int):
    """Meta-World's environment as ``_make_tasks`` sets it up, drawing from its
    own seeded generator rather than NumPy's global one."""
    import metaworld.env_dict as env_dict

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    env._set_task_called = True
    env._freeze_rand_vec = False
    env.seeded_rand_vec = True
    env.seed(seed)
    return env


class _DrawnAgain(Exception):
    pass


def metaworld_accepts(task: str, vectors: np.ndarray) -> np.ndarray:
    """Whether Meta-World's ``reset_model`` takes each vector as drawn.

    The vector is frozen in, as ``set_task`` does; a vector its rejection loop
    refuses would be asked for a second time (where frozen, Meta-World would
    loop forever)."""
    env = metaworld_env(task, 0)
    env._freeze_rand_vec = True
    calls = []

    def counted_draw():
        calls.append(None)
        if len(calls) > 1:
            raise _DrawnAgain
        return env._last_rand_vec

    env._get_state_rand_vec = counted_draw
    accepted = []
    for vector in vectors:
        calls.clear()
        env._last_rand_vec = np.array(vector, dtype=np.float64)
        try:
            env.reset_model()
            accepted.append(True)
        except _DrawnAgain:
            accepted.append(False)
    env.close()
    return np.array(accepted)


def metaworld_reset_space(task: str) -> tuple[np.ndarray, np.ndarray]:
    space = metaworld_env(task, 0)._random_reset_space
    return np.asarray(space.low), np.asarray(space.high)


def port_draws(task: str, n: int, seed: int) -> np.ndarray:
    tasks = mb.MT1(task, seed=seed, n_goals=n).train_tasks
    return np.asarray(mb.rand_vecs_for_env(tasks, task), dtype=np.float64)


def nearest_goal(vectors: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` draws whose object is nearest its goal in xy, where a
    rejection loop with a wrong rule or threshold shows first (any ``n`` for a
    vector without a goal)."""
    if vectors.shape[1] != 6:
        return vectors[:n]
    distance = np.linalg.norm(vectors[:, :2] - vectors[:, 3:5], axis=1)
    return vectors[np.argsort(distance)[:n]]


def check_in_reset_space(task: str, vectors: np.ndarray) -> None:
    low, high = metaworld_reset_space(task)
    assert vectors.shape[1:] == low.shape
    below = np.max(low - vectors, axis=0)
    above = np.max(vectors - high, axis=0)
    assert np.all(below <= BOUND_TOLERANCE), (task, below)
    assert np.all(above <= BOUND_TOLERANCE), (task, above)


def check_accepted(task: str, vectors: np.ndarray) -> None:
    refused = np.flatnonzero(~metaworld_accepts(task, vectors))
    assert refused.size == 0, (task, vectors[refused])


@pytest.mark.parametrize("task", SAMPLERS)
def test_goals_lie_in_metaworld_reset_space_and_pass_its_rejection_loop(task):
    """Catches a reset bound copied wrong from Meta-World, or a rejection loop
    missing, with the wrong threshold or comparing the wrong points: goals
    Meta-World never draws, some of which its own reset would loop on.
    sweep-into's loop compared the object with the drawn goal instead of the
    fixed one, so that 0.03% of its draws were goals Meta-World refuses: of
    20000 draws, those nearest their goal are offered to Meta-World's loop."""
    vectors = port_draws(task, 20000, seed=0)
    check_in_reset_space(task, vectors)
    check_accepted(task, nearest_goal(vectors, 200))


@pytest.mark.slow
def test_every_mt50_goal_lies_in_metaworld_reset_space_and_passes_its_loop():
    """Catches, on any of the 50 tasks, a goal Meta-World would not draw."""
    benchmark = mb.MT50(seed=0)
    for task in benchmark.train_classes:
        vectors = np.asarray(
            mb.rand_vecs_for_env(benchmark.train_tasks, task), np.float64
        )
        assert vectors.shape[0] == 50
        check_in_reset_space(task, vectors)
        check_accepted(task, vectors)


@pytest.mark.parametrize("seed", [None, 3])
def test_ml1_tests_on_other_goals_than_it_trains_on(seed):
    """Catches meta-testing on the training goals: Meta-World draws ML1's test
    goals with seed + 1 (metaworld/__init__.py, ML1), unseeded draws when
    seed is None, so the two sets never share a goal."""
    benchmark = mb.ML1("reach-v3", seed=seed)
    train = {tuple(task.rand_vec) for task in benchmark.train_tasks}
    test = {tuple(task.rand_vec) for task in benchmark.test_tasks}
    assert len(train) == len(test) == 50
    assert not train & test


def test_ml1_draws_its_test_goals_with_the_next_seed():
    """Catches ML1's test goals drawn from another seed than Meta-World's
    seed + 1, which would change every published ML1 test set for a seed."""
    test = mb.ML1("reach-v3", seed=3).test_tasks
    next_train = mb.ML1("reach-v3", seed=4).train_tasks
    np.testing.assert_array_equal(
        mb.rand_vecs_for_env(test, "reach-v3"),
        mb.rand_vecs_for_env(next_train, "reach-v3"),
    )

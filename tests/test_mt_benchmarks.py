"""The benchmarks draw Meta-World's goals, show or hide them as Meta-World does,
and end ML test episodes at success.

The oracle is Meta-World 3.1.2:

- ``_make_tasks`` (metaworld/__init__.py:114) draws each task's reset vectors
  by resetting the environment unfrozen: uniform on its
  ``_random_reset_space`` (sawyer_xyz_env.py:697, ``_get_state_rand_vec``),
  drawn again by ``reset_model``'s rejection loop until accepted (e.g.
  sawyer_reach_v3.py:127).
  The port draws with its own JAX generator, so a seed gives Meta-World's
  distribution, not its vectors. Every vector must lie in the reset space and
  be one Meta-World's own loop accepts, and the port's draws and Meta-World's
  must come from one distribution.
- The benchmarks hold the tasks of ``metaworld.env_dict``'s lists, in their
  order (MT50 is ``ALL_V3_ENVIRONMENTS``).
- MT benchmarks are goal-visible (``_MT_OVERRIDE``: the last three of the 39
  observation entries are the goal) and ML benchmarks goal-hidden
  (``_ML_OVERRIDE``: zeros there).
- ML1 draws its test goals with ``seed + 1``: other goals than its train goals.
- ``make_ml_envs_test`` ends an episode at success
  (``AutoTerminateOnSuccessWrapper``: ``terminated = info["success"] == 1.0``),
  and gymnasium's same-step autoreset then returns the reset observation.
- A done lane restarts on a task drawn uniformly, with replacement, where
  ``task_select="random"`` (``RandomTaskSelectWrapper``, wrappers.py:116), and
  on its own task where ``"pseudorandom"`` (``PseudoRandomTaskSelectWrapper``,
  wrappers.py:178); either way from Meta-World's reset of that task, which
  does not depend on the episodes before it.
- A done lane's last observation is in ``info["final_obs"]``, flagged by
  ``info["_final_obs"]``, as Gymnasium's SAME_STEP vector environments return
  it (Meta-World's default ``autoreset_mode``).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from metaworld_mjx import mt_benchmarks as mb
from metaworld_mjx.env_dict import ENV_CLS_MAP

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

#: Per comparison in the two-sample tests. The full sweep makes about 250
#: (50 tasks, 3 or 6 entries and the object-goal distance), so the chance that
#: any fails for draws from one distribution is under 0.3% (Bonferroni); the
#: seeds are fixed, so the outcome is too.
ALPHA = 1e-5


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


def metaworld_draws(task: str, n: int, seed: int) -> np.ndarray:
    """``n`` reset vectors drawn as ``_make_tasks`` draws them: one unfrozen
    reset each, keeping ``_last_rand_vec``."""
    env = metaworld_env(task, seed)
    vectors = []
    for _ in range(n):
        env.reset()
        vectors.append(env._last_rand_vec.copy())
    env.close()
    return np.array(vectors)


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
    """``n`` of the port's reset vectors, repeats kept: the benchmarks refuse
    repeated goals, and a one-entry reset space drawn in float32 repeats
    within a few thousand draws."""
    return mb.sample_rand_vecs(task, n, jax.random.key(seed))


def nearest_goal(vectors: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` draws whose object is nearest its goal in xy, where a
    rejection loop with a wrong rule or threshold shows first (any ``n`` for a
    vector without a goal)."""
    if vectors.shape[1] != 6:
        return vectors[:n]
    distance = np.linalg.norm(vectors[:, :2] - vectors[:, 3:5], axis=1)
    return vectors[np.argsort(distance)[:n]]


def check_in_reset_space(task: str, vectors: np.ndarray) -> None:
    """Every vector inside Meta-World's reset box. Catches a bound wider than
    Meta-World's or shifted out of it, not a narrower one (a sampler that
    never reaches part of the box): the law test catches that."""
    low, high = metaworld_reset_space(task)
    assert vectors.shape[1:] == low.shape
    below = np.max(low - vectors, axis=0)
    above = np.max(vectors - high, axis=0)
    assert np.all(below <= BOUND_TOLERANCE), (task, below)
    assert np.all(above <= BOUND_TOLERANCE), (task, above)


def check_accepted(task: str, vectors: np.ndarray) -> None:
    """Meta-World's rejection loop takes every vector. Catches the port
    accepting what Meta-World refuses (no loop, a threshold below
    Meta-World's, other points compared), not the port refusing what
    Meta-World accepts (a threshold above Meta-World's): the law test on the
    object-goal distance catches that."""
    refused = np.flatnonzero(~metaworld_accepts(task, vectors))
    assert refused.size == 0, (task, vectors[refused])


def check_same_distribution(task: str, n: int, seed: int) -> None:
    ours = port_draws(task, n, seed)
    theirs = metaworld_draws(task, n, seed)
    low, high = metaworld_reset_space(task)
    for i in np.flatnonzero(low == high):
        # A fixed entry: Meta-World's value, to float32 rounding.
        np.testing.assert_allclose(ours[:, i], low[i], rtol=0, atol=BOUND_TOLERANCE)
    columns = {
        f"entry {i}": (ours[:, i], theirs[:, i]) for i in np.flatnonzero(low < high)
    }
    if low.size == 6:
        # What the rejection loops threshold: the object-goal distance in xy.
        columns["xy distance"] = (
            np.linalg.norm(ours[:, :2] - ours[:, 3:5], axis=1),
            np.linalg.norm(theirs[:, :2] - theirs[:, 3:5], axis=1),
        )
    for name, (a, b) in columns.items():
        p = stats.ks_2samp(a, b).pvalue
        assert p > ALPHA, f"{task} {name}: two-sample KS p = {p:.2e}"


@pytest.mark.parametrize("task", SAMPLERS)
def test_goals_lie_in_metaworld_reset_space_and_pass_its_rejection_loop(task):
    """Catches goals Meta-World never draws, some of which its own reset
    would loop on: a reset bound wider than Meta-World's, or a rejection loop
    missing, with a threshold below Meta-World's or comparing the wrong
    points. sweep-into's loop compared the object with the drawn goal instead
    of the fixed one, so that 0.03% of its draws were goals Meta-World
    refuses: of 20000 draws, the 200 nearest their goal are offered to
    Meta-World's loop. A bound narrower than Meta-World's or a threshold above
    it passes here; the law tests catch those."""
    vectors = port_draws(task, 20000, seed=0)
    check_in_reset_space(task, vectors)
    check_accepted(task, nearest_goal(vectors, 200))


@pytest.mark.parametrize("task", ["box-close-v3", "coffee-push-v3"])
def test_goals_follow_metaworld_distribution(task):
    """Catches a sampler that stays in bounds and passes the loop but draws
    with another law: a loop that clips instead of drawing again, a threshold
    above Meta-World's, or entries drawn from a narrower range. With 400 draws
    a side the two-sample KS test at ALPHA refuses at D > 0.175, so it detects
    a law moved by a quarter of an entry's range, not a small move. Meta-World's loops
    refuse about 60% of the uniform draws on these two tasks, the most of
    any."""
    check_same_distribution(task, n=400, seed=0)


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


@pytest.mark.slow
@pytest.mark.parametrize("task", list(ENV_CLS_MAP))
def test_goals_follow_metaworld_distribution_on_every_task(task):
    """Catches, on any task, goals in bounds but with another law (2000 draws
    a side: KS refuses at D > 0.078, a law moved by a tenth of an entry's
    range), and goals Meta-World's loop refuses even where they are rare: of
    100000 draws, the 1000 nearest their goal are offered to it."""
    check_same_distribution(task, n=2000, seed=1)
    vectors = port_draws(task, 100_000, seed=2)
    check_in_reset_space(task, vectors)
    check_accepted(task, nearest_goal(vectors, 1000))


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


def metaworld_lists() -> dict[str, tuple[list[str], list[str]]]:
    """Each benchmark's train and test task names, from ``metaworld.env_dict``
    (MT1 and ML1 aside)."""
    import metaworld.env_dict as mw

    return {
        "MT10": (list(mw.MT10_V3), []),
        "MT25": (list(mw.MT25_V3), []),
        "MT50": (list(mw.MT50_V3), []),
        "ML10": (list(mw.ML10_V3["train"]), list(mw.ML10_V3["test"])),
        "ML25": (list(mw.ML25_V3["train"]), list(mw.ML25_V3["test"])),
        "ML45": (list(mw.ML45_V3["train"]), list(mw.ML45_V3["test"])),
    }


def test_benchmark_task_lists_are_metaworlds():
    """Catches a task list copied wrong from Meta-World: a task missing,
    misspelt, on the wrong side of an ML split, or out of order (the MT
    environments are built in that order, and MT's one-hot ids follow it)."""
    ours = {
        "MT10": (mb.MT10_ENV_NAMES, ()),
        "MT25": (mb.MT25_ENV_NAMES, ()),
        "MT50": (mb.MT50_ENV_NAMES, ()),
        "ML10": (mb.ML10_TRAIN_ENV_NAMES, mb.ML10_TEST_ENV_NAMES),
        "ML25": (mb.ML25_TRAIN_ENV_NAMES, mb.ML25_TEST_ENV_NAMES),
        "ML45": (mb.ML45_TRAIN_ENV_NAMES, mb.ML45_TEST_ENV_NAMES),
    }
    for name, (train, test) in metaworld_lists().items():
        assert list(ours[name][0]) == train, name
        assert list(ours[name][1]) == test, name


@pytest.mark.slow
@pytest.mark.parametrize("name", ["MT10", "MT25", "MT50", "ML10", "ML25", "ML45"])
def test_benchmark_holds_metaworlds_tasks_goal_shown_in_mt_hidden_in_ml(name):
    """Catches a benchmark class built from another list than Meta-World's
    (ML10's test tasks among its train tasks, say), without Meta-World's 50
    goals a task, or with the goal shown in ML or hidden in MT (Meta-World:
    _MT_OVERRIDE, _ML_OVERRIDE)."""
    train, test = metaworld_lists()[name]
    benchmark = getattr(mb, name)(seed=0)
    assert list(benchmark.train_classes) == train
    assert list(benchmark.test_classes) == test
    assert [t.env_name for t in benchmark.train_tasks] == [
        task for task in train for _ in range(50)
    ]
    assert [t.env_name for t in benchmark.test_tasks] == [
        task for task in test for _ in range(50)
    ]
    hidden = name.startswith("ML")
    tasks = benchmark.train_tasks + benchmark.test_tasks
    assert all(t.partially_observable == hidden for t in tasks)


def test_ml_test_and_train_makers_are_configured_as_metaworlds():
    """Catches ML test episodes that run past success, train episodes that end
    at it, or a task order other than Meta-World's pseudorandom cycling."""
    import metaworld

    for ours, theirs in (
        (mb.make_ml_envs_test, metaworld.make_ml_envs_test),
        (mb.make_ml_envs_train, metaworld.make_ml_envs_train),
    ):
        assert ours.keywords == theirs.keywords


@functools.cache
def metaworld_goal_observations(task: str, rand_vec: tuple, observable: bool):
    """Meta-World's goal entries (36:39) at reset and after one still step."""
    env = metaworld_env(task, 0)
    env._partially_observable = not observable
    env.__dict__.pop("sawyer_observation_space", None)
    env._freeze_rand_vec = True
    env._last_rand_vec = np.array(rand_vec, dtype=np.float64)
    obs, _ = env.reset()
    stepped, *_ = env.step(np.zeros(4))
    assert obs.shape == env.observation_space.shape == (39,)
    return obs[36:], stepped[36:]


@pytest.mark.slow
@pytest.mark.parametrize("observable", [True, False], ids=["MT", "ML"])
def test_goal_is_observed_in_mt_and_hidden_in_ml(observable):
    """Catches an MT benchmark built goal-hidden (its policy cannot tell its 50
    goals apart) or an ML one that leaks the goal it must infer, at reset
    and after a step; and a frame stack that does not start from the reset
    state (Meta-World's reset copies obs[:18] into obs[18:36])."""
    make = mb.make_mt_envs if observable else mb.make_ml_envs
    venv = make("reach-v3", seed=0, num_envs=2)
    state = venv.reset(jax.random.key(0))
    stepped = venv.step(state, jnp.zeros((2, 4)))
    obs, stepped_obs = np.asarray(state.obs), np.asarray(stepped.obs)
    assert obs.shape == (2, 39)
    np.testing.assert_array_equal(obs[:, 18:36], obs[:, :18])
    rand_vecs = np.asarray(venv.rand_vecs)[np.asarray(state.info["task_idx"])]
    for lane, rand_vec in enumerate(rand_vecs):
        at_reset, after_step = metaworld_goal_observations(
            "reach-v3", tuple(rand_vec.tolist()), observable
        )
        # The goal in float32 against float64: 6e-8 at 0.9.
        np.testing.assert_allclose(obs[lane, 36:], at_reset, rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            stepped_obs[lane, 36:], after_step, rtol=0, atol=1e-6
        )


@pytest.mark.slow
def test_ml_test_episode_ends_at_first_success_and_restarts_its_task():
    """Catches terminate_on_success ignored (ML test episodes then run to 500
    steps and count late successes), set before success, or a done lane not
    restarted from its task's reset (gymnasium's same-step autoreset)."""
    import metaworld.policies as policies

    task = "reach-v3"
    tasks = mb.MT1(task, seed=0).train_tasks
    # Goal-visible so that Meta-World's scripted expert can reach the goal.
    venv = mb.VectorEnv(
        task,
        mb.rand_vecs_for_env(tasks, task)[:2],
        2,
        partially_observable=False,
        task_select="pseudorandom",
        terminate_on_success=True,
    )
    policy = policies.ENV_POLICY_MAP[task]()
    state = venv.reset(jax.random.key(0))
    first_obs = np.asarray(state.obs)
    succeeded = np.zeros(2, dtype=bool)
    for _ in range(150):
        actions = np.stack(
            [policy.get_action(o) for o in np.asarray(state.obs, np.float64)]
        )
        state = venv.step(state, jnp.asarray(actions, jnp.float32))
        success = np.asarray(state.metrics["success"]) == 1.0
        np.testing.assert_array_equal(np.asarray(state.terminated) == 1.0, success)
        for lane in np.flatnonzero(success):
            np.testing.assert_array_equal(np.asarray(state.obs)[lane], first_obs[lane])
            assert int(state.info["path_length"][lane]) == 0
        succeeded |= success
        if succeeded.all():
            break
    assert succeeded.all()


def metaworld_episode(task: str, rand_vec, actions) -> tuple[np.ndarray, np.ndarray]:
    """Meta-World's observations (the reset's first) and rewards from a reset
    into the frozen ``rand_vec``, then each action in turn, goal shown (MT)."""
    env = metaworld_env(task, 0)
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._freeze_rand_vec = True
    env._last_rand_vec = np.array(rand_vec, dtype=np.float64)
    obs, _ = env.reset()
    observations, rewards = [obs], []
    for action in actions:
        obs, reward, *_ = env.step(np.asarray(action, dtype=np.float64))
        observations.append(obs)
        rewards.append(reward)
    env.close()
    return np.array(observations), np.array(rewards)


#: The port's observation against Meta-World's from the same reset vector and
#: actions, in free space: checks.md measures reach-v3 and bin-picking-v3 within
#: 1.5e-4 at reset and 5e-4 a step later (one_step.py, float32 against
#: float64); a restart on the wrong task moves the object or goal by
#: centimetres.
OBS_TOLERANCE = 1e-3


def short_episodes(task: str, n_tasks: int, num_envs: int, steps: int, **kwargs):
    """A goal-shown VectorEnv over ``n_tasks`` of MT1's goals whose episodes
    end after ``steps`` steps (Meta-World's TimeLimit at max_path_length)."""
    rand_vecs = mb.rand_vecs_for_env(mb.MT1(task, seed=0).train_tasks, task)
    return mb.VectorEnv(
        task,
        rand_vecs[:n_tasks],
        num_envs,
        partially_observable=False,
        max_path_length=steps,
        **kwargs,
    )


@pytest.mark.parametrize("num_envs", [1, 2])
@pytest.mark.parametrize("task_select", ["random", "pseudorandom"])
def test_mt1_steps_with_one_lane_or_two(task_select, num_envs):
    """Catches the autoreset taking MuJoCo Warp's shared contact counters,
    shape (1,), for a lane axis when there is one lane: make_mt_envs's
    default (num_envs=1) then failed to trace its step. Traced, not run."""
    venv = mb.make_mt_envs(
        "reach-v3", seed=0, num_envs=num_envs, task_select=task_select
    )
    state = jax.eval_shape(venv.reset, jax.random.key(0))
    actions = jnp.zeros((num_envs, 4), dtype=jnp.float32)
    stepped = jax.eval_shape(venv.step, state, actions)
    assert stepped.obs.shape == (num_envs, 39)
    assert stepped.info["task_idx"].shape == (num_envs,)


@pytest.mark.slow
@pytest.mark.parametrize("task_select", ["random", "pseudorandom"])
def test_a_done_lane_restarts_on_a_task_drawn_as_metaworlds_wrappers_draw_it(
    task_select,
):
    """Catches MT lanes that keep their episode's task when it ends, where
    Meta-World draws one at every reset, autoreset included
    (RandomTaskSelectWrapper, sample_tasks_on_reset on: wrappers.py:116), a
    draw that is not uniform with replacement (np_random.choice over the
    tasks), ML lanes that change task without sample_tasks
    (PseudoRandomTaskSelectWrapper, off), and a restart into the wrong task's
    reset. Episodes of one step: every step restarts every lane."""
    n_tasks, num_envs, steps = 4, 8, 25
    venv = short_episodes(
        "reach-v3", n_tasks, num_envs, steps=1, task_select=task_select
    )
    rand_vecs = np.asarray(venv.rand_vecs, dtype=np.float64)
    metaworld_resets = [
        metaworld_episode("reach-v3", rand_vec, [])[0][0] for rand_vec in rand_vecs
    ]
    state = venv.reset(jax.random.key(0))
    before = np.asarray(state.info["task_idx"])
    drawn, kept = [], 0
    for _ in range(steps):
        state = venv.step(state, jnp.zeros((num_envs, 4)))
        assert np.all(np.asarray(state.truncated) == 1.0)
        after = np.asarray(state.info["task_idx"])
        for lane, task in enumerate(after):
            np.testing.assert_allclose(
                np.asarray(state.obs)[lane],
                metaworld_resets[task],
                rtol=0,
                atol=OBS_TOLERANCE,
            )
        drawn.extend(after)
        kept += int(np.sum(after == before))
        before = after
    restarts = steps * num_envs
    if task_select == "pseudorandom":
        assert kept == restarts
        return
    counts = np.bincount(drawn, minlength=n_tasks)
    assert stats.chisquare(counts).pvalue > ALPHA, counts
    # With replacement a restart keeps its task with probability 1/n_tasks.
    assert stats.binomtest(kept, restarts, 1 / n_tasks).pvalue > ALPHA, kept


@pytest.mark.slow
def test_a_lane_restarted_on_another_task_rewards_as_metaworld_after_a_reset():
    """Catches a restart that keeps state of the ended episode: bin-picking
    scales its in-place term by the object's distance to the bin at the
    episode's first step (target_to_obj_init, cleared by reset_model,
    sawyer_bin_picking_v3.py:143); kept from another task's episode, whose
    object started elsewhere, the first rewards after the restart are not
    Meta-World's. Meta-World's reset into a task is bitwise the same after
    another task's episode (checked on all 50 tasks, C MuJoCo), so its fresh
    reset is the oracle."""
    task, num_envs, steps = "bin-picking-v3", 8, 2
    venv = short_episodes(task, 2, num_envs, steps, task_select="random")
    rand_vecs = np.asarray(venv.rand_vecs, dtype=np.float64)
    still = np.zeros(4)
    _, metaworld_rewards = zip(
        *(metaworld_episode(task, rand_vec, [still] * steps) for rand_vec in rand_vecs)
    )
    state = venv.reset(jax.random.key(1))
    first = np.asarray(state.info["task_idx"])
    for _ in range(steps):
        state = venv.step(state, jnp.zeros((num_envs, 4)))
    second = np.asarray(state.info["task_idx"])
    rewards = []
    for _ in range(steps):
        state = venv.step(state, jnp.zeros((num_envs, 4)))
        rewards.append(np.asarray(state.reward))
    switched = np.flatnonzero(first != second)
    assert switched.size > 0, "no lane changed task; the test checks nothing"
    for lane in switched:
        # Rewards are smooth in the state here (no contact, no threshold
        # crossed): the observation gap above, times slopes of order one.
        np.testing.assert_allclose(
            np.array(rewards)[:, lane],
            metaworld_rewards[second[lane]],
            rtol=0,
            atol=OBS_TOLERANCE,
        )


@pytest.mark.slow
def test_a_done_lane_returns_its_last_observation_as_gymnasiums_vector_envs_do():
    """Catches the last observation of an ended episode dropped, or replaced
    by the restart's (a learner then bootstraps a truncated return from the
    next episode's start): Gymnasium's vector environments in SAME_STEP mode,
    Meta-World 3.1.2's default (make_mt_envs, autoreset_mode), return the reset
    observation and put the last one in info["final_obs"], flagged per lane
    by info["_final_obs"] (gymnasium/vector/sync_vector_env.py:318-334)."""
    task, num_envs, steps = "reach-v3", 4, 3
    venv = short_episodes(task, 2, num_envs, steps, task_select="random")
    rand_vecs = np.asarray(venv.rand_vecs, dtype=np.float64)
    # The hand moves 1 cm a step along x, so the last observation is not the
    # reset's.
    push = np.array([1.0, 0.0, 0.0, 0.0])
    episodes = [metaworld_episode(task, rv, [push] * steps)[0] for rv in rand_vecs]
    state = venv.reset(jax.random.key(2))
    np.testing.assert_array_equal(np.asarray(state.info["_final_obs"]), False)
    tasks = np.asarray(state.info["task_idx"])
    for step in range(1, steps + 1):
        state = venv.step(
            state, jnp.tile(jnp.asarray(push, jnp.float32), (num_envs, 1))
        )
        done = step == steps
        np.testing.assert_array_equal(np.asarray(state.info["_final_obs"]), done)
        for lane, task_idx in enumerate(tasks):
            np.testing.assert_allclose(
                np.asarray(state.info["final_obs"])[lane],
                episodes[task_idx][step],
                rtol=0,
                atol=OBS_TOLERANCE,
            )
    restarted = np.asarray(state.info["task_idx"])
    for lane, task_idx in enumerate(restarted):
        np.testing.assert_allclose(
            np.asarray(state.obs)[lane],
            episodes[task_idx][0],
            rtol=0,
            atol=OBS_TOLERANCE,
        )


@pytest.mark.slow
def test_a_vector_env_holds_the_contacts_of_64_lanes_pressing_buttons():
    """Catches a per-lane contact room below what the busiest task holds:
    MuJoCo Warp's contact buffer is shared by all lanes and sized
    num_envs * _NACONMAX_PER_LANE, and a step that overflows it raises.
    button-press-v3 under Meta-World's expert holds the most of the 50 tasks
    (64 contacts in a world, 57 a world over a batch of 8); with 32 slots a
    lane, 64 lanes overflow once the button is pressed."""
    from metaworld import policies

    task, num_envs = "button-press-v3", 64
    rand_vecs = mb.rand_vecs_for_env(mb.MT1(task, seed=0).train_tasks, task)
    venv = mb.VectorEnv(task, rand_vecs, num_envs, partially_observable=False)
    expert = policies.ENV_POLICY_MAP[task]()
    state = venv.reset(jax.random.key(0))
    pressed = np.zeros(num_envs, dtype=bool)
    for _ in range(200):
        obs = np.asarray(state.obs, dtype=np.float64)
        actions = np.stack([expert.get_action(o) for o in obs])
        state = venv.step(state, jnp.asarray(actions, dtype=jnp.float32))
        pressed |= np.asarray(state.metrics["success"]) == 1.0
    # Most lanes reached the button, where the contacts are.
    assert pressed.mean() > 0.5

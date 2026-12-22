"""tools/curves.py's pairing of the two sides and its evaluation's draws.

Contract (its docstring): seed s of metaworld-mjx trains on the 50 goals
that Meta-World's gymnasium.make("Meta-World/MT1", env_name, seed=s) draws
its episodes from; an evaluation's episode draws its goal from (seed, step,
episode) alone, so a run resumed in a new process evaluates on the
episodes of the run never cut. The "metaworld" side's training layer
(ModelFields) changes no step of Meta-World's, and with it a copy Ajax's
checkpoint restores in a new pool steps on its own episode's bodies. A
record file's last line cut short is dropped, the rest kept.
"""

import gymnasium
import numpy as np
import pytest

from curves import (
    EPISODE_STEPS,
    TRAINING_ID,
    episode_seed,
    metaworld_env,
    metaworld_goals,
    read_records,
)


def goal_after_seeding(seed: int, step: int, episode: int):
    env = metaworld_env("push-v3", seed)
    env.unwrapped.seed(episode_seed(seed, step, episode))
    env.reset()
    return tuple(env.unwrapped._last_rand_vec)


def test_metaworld_draws_its_goals_from_the_50_metaworld_mjx_trains_on():
    goals = {tuple(t.rand_vec) for t in metaworld_goals("push-v3", seed=3)}
    reference = metaworld_env("push-v3", seed=3)
    for _ in range(5):
        reference.reset()
        assert tuple(reference.unwrapped._last_rand_vec) in goals
    assert len(goals) == 50


def test_an_evaluation_episode_draws_the_same_goal_in_a_fresh_process():
    # Two environments built apart stand for the uncut and the resumed run.
    assert goal_after_seeding(3, 20_000, 1) == goal_after_seeding(3, 20_000, 1)
    draws = {goal_after_seeding(3, 20_000, episode) for episode in range(6)}
    assert len(draws) > 1


def test_the_training_layer_changes_no_step_of_metaworlds():
    """Catches a layer that moves the physics (writing stale fields back, say):
    the training environment must be Meta-World's, step for step."""
    plain = metaworld_env("drawer-open-v3", seed=2)
    layered = gymnasium.make(
        TRAINING_ID, env_name="drawer-open-v3", seed=2, max_episode_steps=500
    )
    actions = np.random.default_rng(0).uniform(-1, 1, (EPISODE_STEPS + 20, 4))
    plain.reset(), layered.reset()
    for action in actions:  # through a truncation and the next reset
        a, b = plain.step(action), layered.step(action)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:4] == b[1:4]
        if a[3]:
            np.testing.assert_array_equal(plain.reset()[0], layered.reset()[0])


def test_a_copy_restored_in_a_new_pool_steps_on_its_episodes_drawer():
    """Catches the resume bug of Ajax's Gymnasium checkpoint, which saves no
    model field: drawer-open's reset moves the drawer's body in the MjModel,
    and a copy rebuilt in a new process kept the drawer of the reset that
    built it (x = -0.083 instead of the episode's), so its observations and
    rewards after the resume were another episode's. A new pool stands for
    the new process; its first reset draws the first episode's goal, so the
    state saved is the second episode's. C MuJoCo in float64, one process:
    the steps must agree exactly."""
    pytest.importorskip("ajax")
    import jax
    from ajax.environments.gymnasium import restore_copies, with_copies_saved

    from curves import training_env

    key, action = jax.random.PRNGKey(0), np.array([0.3, -0.5, 0.2, 1.0], np.float32)
    env = training_env("metaworld", "drawer-open-v3", 0)
    _, state = env.reset(key)
    for _ in range(EPISODE_STEPS + 3):
        _, state, *_ = env.step(key, state, action)
    resumed = training_env("metaworld", "drawer-open-v3", 0)
    restore_copies(resumed, with_copies_saved(env, state))
    for _ in range(3):
        obs, state, reward, *_ = env.step(key, state, action)
        again, _, reward_again, *_ = resumed.step(key, state, action)
        np.testing.assert_array_equal(np.asarray(again), np.asarray(obs))
        assert float(reward_again) == float(reward)


def test_a_last_line_cut_short_is_dropped_and_the_file_repaired(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text('{"end": 100}\n{"end": 200}\n{"end": 3')
    assert read_records(path) == [{"end": 100}, {"end": 200}]
    assert path.read_text().endswith('{"end": 3')  # read only
    assert read_records(path, repair=True) == [{"end": 100}, {"end": 200}]
    assert path.read_text() == '{"end": 100}\n{"end": 200}\n'
    path.write_text('{"end": 1')
    assert read_records(path, repair=True) == [] and path.read_text() == ""

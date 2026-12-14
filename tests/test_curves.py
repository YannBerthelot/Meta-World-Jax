"""tools/curves.py's pairing of the two sides and its evaluation's draws.

Contract (its docstring): seed s of metaworld-mjx trains on the 50 goals
that Meta-World's gymnasium.make("Meta-World/MT1", env_name, seed=s) draws
its episodes from; an evaluation's episode draws its goal from (seed, step,
episode) alone, so a run resumed in a new process evaluates on the
episodes of the run never cut.
"""

from curves import episode_seed, metaworld_env, metaworld_goals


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

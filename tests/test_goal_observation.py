"""The goal bounds the port clips observations to are Meta-World's.

Meta-World clips the goal block of a fully observable observation to each
task's goal_space. The port holds those bounds as constants
(src/metaworld_mjx/envs/_goal_spaces.py); a bound copied wrongly clips the
goal the agent sees. Meta-World's goal_space is float64 numbers written in
its task files, so they must agree exactly up to float32 rounding (1e-6).
Five tasks run by default; the other 45 are in the slow tier.
"""

import numpy as np
import pytest

from metaworld_mjx.envs._goal_spaces import GOAL_SPACES

DEFAULT = {
    "assembly-v3",
    "basketball-v3",
    "button-press-topdown-wall-v3",
    "door-lock-v3",
    "pick-place-v3",
}
TASKS = [
    task if task in DEFAULT else pytest.param(task, marks=pytest.mark.slow)
    for task in sorted(GOAL_SPACES)
]


def metaworld_goal_space(task: str):
    import metaworld.env_dict as env_dict

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    return env.goal_space.low, env.goal_space.high


def test_every_task_has_bounds():
    """Catches a task added or renamed without its goal bounds."""
    import metaworld.env_dict as env_dict

    assert sorted(GOAL_SPACES) == sorted(env_dict.ALL_V3_ENVIRONMENTS)


@pytest.mark.parametrize("task", TASKS)
def test_goal_bounds_are_metaworlds(task):
    """Catches a goal bound copied wrongly from a task file."""
    low, high = metaworld_goal_space(task)
    np.testing.assert_allclose(GOAL_SPACES[task][0], low, atol=1e-6, rtol=0)
    np.testing.assert_allclose(GOAL_SPACES[task][1], high, atol=1e-6, rtol=0)

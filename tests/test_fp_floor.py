"""tools/fp_floor.py rounds Meta-World's reset state to float32 and nothing more.

The noise floor it measures is only meaningful if the rounded start differs
from Meta-World's by float32 rounding alone and its first observation is
built as Meta-World's reset builds it (previous half equal to the current).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
pytest.importorskip("metaworld")

from fp_floor import rounded_reset


def test_rounded_reset_moves_the_state_by_float32_rounding_only():
    """Catches a rounding that misses the joints, moves them by more than
    float32's resolution, or leaves a stale first observation."""
    from metaworld import env_dict

    env = env_dict.ALL_V3_ENVIRONMENTS["push-back-v3"]()
    env._partially_observable = False  # as same_policy.metaworld_side sets it up
    env._freeze_rand_vec = False
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(0)
    env.reset()
    qpos = env.data.qpos.copy()

    obs = rounded_reset(env)

    np.testing.assert_array_equal(env.data.qpos, qpos.astype(np.float32))
    np.testing.assert_allclose(env.data.qpos, qpos, rtol=2**-23, atol=0)
    np.testing.assert_array_equal(obs[18:36], obs[:18])
    np.testing.assert_allclose(obs[:18], env._get_curr_obs_combined_no_goal())

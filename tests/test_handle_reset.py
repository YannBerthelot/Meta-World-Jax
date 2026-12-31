"""A handle task's first observation is Meta-World's, given its reset vector.

Meta-World's reset runs reset_model twice; the second settles the hand for 50
steps with the box already where the first placed it, and the gripper rests
on the handle while it settles, so where the hand ends depends on the box.
Bug caught: settling the hand with the box at the model's default and moving
the box afterwards, which put the first observation's hand up to 5.5e-3 off
(episode 3 of seed 0 on handle-press-v3, along x).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
from one_step import reference_states


@pytest.mark.parametrize("task", ["handle-press-v3", "handle-pull-v3"])
def test_reset_from_metaworld_reset_vector_gives_metaworld_first_observation(task):
    reference = reference_states(task, episodes=4, steps=0, every=1, seed=0)
    env = make(task, config=SawyerXYZConfig(partially_observable=False))
    reset = jax.jit(env.reset)
    for episode in reference:
        state = reset(jax.random.key(0), jnp.asarray(episode["rand_vec"]))
        # Float32 Warp against float64 C MuJoCo after 250 substeps of
        # settling: the other tasks' reset gaps are below 2e-4 (checks.md).
        np.testing.assert_allclose(state.obs, episode["reset_obs"], atol=1e-3)

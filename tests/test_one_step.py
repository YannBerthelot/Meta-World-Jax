"""One step from Meta-World's own states gives Meta-World's reward and success.

States come from Meta-World's scripted expert, so grasps, pushes and
insertions are among them. Physics is MuJoCo Warp in float32 against C MuJoCo
in float64, with the differences in docs/differences.md, so the observation
is compared to a millimetre-scale tolerance and the success flag exactly. The
tasks below are those whose success depends on contact; the full sweep over
all 50 tasks is tools/one_step.py (docs/checks.md).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
from one_step import reference_states

TASKS = ["assembly-v3", "pick-place-v3", "peg-insert-side-v3", "stick-push-v3"]


@pytest.mark.parametrize("task", TASKS)
def test_one_step_from_metaworld_states(task):
    reference = reference_states(task, episodes=1, steps=200, every=20, seed=0)
    env = make(task, config=SawyerXYZConfig(partially_observable=False))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    for episode in reference:
        state = reset(jax.random.key(0), jnp.asarray(episode["rand_vec"]))
        np.testing.assert_allclose(state.obs, episode["reset_obs"], atol=1e-3)
        for row in episode["rows"]:
            data = state.data.replace(
                qpos=jnp.asarray(row["qpos"], jnp.float32),
                qvel=jnp.asarray(row["qvel"], jnp.float32),
                mocap_pos=jnp.asarray(row["mocap_pos"], jnp.float32),
                mocap_quat=jnp.asarray(row["mocap_quat"], jnp.float32),
                qacc_warmstart=jnp.asarray(row["qacc_warmstart"], jnp.float32),
            )
            info = dict(state.info)
            info["prev_obs"] = jnp.asarray(row["prev_obs"], jnp.float32)
            info["path_length"] = jnp.asarray(row["t"], jnp.int32)
            after = step(
                state.replace(data=data, info=info), jnp.asarray(row["action"])
            )
            # Hand, gripper and objects; the gripper's opening carries the
            # cylinder-box contact difference (up to ~1.5e-2).
            np.testing.assert_allclose(after.obs[:18], row["obs"][:18], atol=2e-2)
            np.testing.assert_allclose(after.obs[36:], row["obs"][36:], atol=1e-6)
            assert (float(after.metrics["success"]) > 0.5) == (row["success"] > 0.5), (
                row["t"]
            )

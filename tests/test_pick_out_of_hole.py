"""pick-out-of-hole-v3 pays 10 once the puck is within 5 cm of its goal.

Meta-World's class defines ``_TARGET_RADIUS = 0.02``, but its reward reads
``self.TARGET_RADIUS``, inherited from ``SawyerXYZEnv`` (0.05). The bug this
catches: porting the radius the class defines instead of the one its reward
reads. With 0.02 the port paid about 7 instead of 10 while Meta-World's expert
holds the puck 2.5 to 4 cm from the goal, and the expert's return was 35%
lower than on Meta-World with the same success.

The oracle is Meta-World's own reward, in states of its scripted expert; each
state is copied into the port, which steps once. Only states 2.5 to 4.5 cm
from the goal are compared: there both radii disagree, and float32 physics
(object gap below 1 mm, docs/checks.md) cannot cross either threshold.
"""

import jax
import jax.numpy as jnp
import numpy as np

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
from one_step import reference_states

TASK = "pick-out-of-hole-v3"


def test_puck_within_five_centimetres_of_goal_earns_metaworlds_reward():
    reference = reference_states(TASK, episodes=1, steps=200, every=10, seed=0)
    env = make(TASK, config=SawyerXYZConfig(partially_observable=False))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    episode = reference[0]
    state = reset(jax.random.key(0), jnp.asarray(episode["rand_vec"]))
    rows = [
        row
        for row in episode["rows"]
        if 0.025 < np.linalg.norm(row["obs"][4:7] - row["obs"][36:39]) < 0.045
    ]
    assert len(rows) >= 3, "the expert should hold the puck near its goal"
    for row in rows:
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
        after = step(state.replace(data=data, info=info), jnp.asarray(row["action"]))
        assert row["reward"] == 10.0, row["t"]
        np.testing.assert_allclose(float(after.reward), row["reward"], atol=1e-6)

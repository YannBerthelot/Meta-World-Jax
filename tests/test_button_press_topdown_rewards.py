"""The two top-down button tasks give Meta-World 3.1.2's rewards.

Meta-World 3.1.2 computes the gripper term differently for the two tasks:
button-press-topdown-v3 reads tcp_closed = 1 - obs[3], and
button-press-topdown-wall-v3 reads max(obs[3], 0) (3.0.0 had 1 - obs[3]
for both; with the gripper held open that left the wall task's reward near
0). One step from Meta-World's own states, along its scripted expert, must
give its reward. Tolerance: the rewards are smooth in positions (long-tail
tolerances, Hamacher product, at most 10), and one step from the same state
leaves positions within about 2e-3 (docs/checks.md), so the median gap stays
under 0.05 and every state under 0.5; the 3.0.0 form gave the wall task a
median gap of 4.5.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
from one_step import reference_states


@pytest.mark.parametrize(
    "task", ["button-press-topdown-v3", "button-press-topdown-wall-v3"]
)
def test_one_step_reward_is_metaworlds(task):
    """Catches the wall task's gripper term in 3.0.0's form, or the top-down
    task's in the wall task's."""
    reference = reference_states(task, episodes=1, steps=200, every=20, seed=0)
    env = make(task, config=SawyerXYZConfig(partially_observable=False))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    gaps = []
    for episode in reference:
        state = reset(jax.random.key(0), jnp.asarray(episode["rand_vec"]))
        for row in episode["rows"]:
            data = state.data.replace(
                qpos=jnp.asarray(row["qpos"], state.data.qpos.dtype),
                qvel=jnp.asarray(row["qvel"], state.data.qvel.dtype),
                mocap_pos=jnp.asarray(row["mocap_pos"], state.data.mocap_pos.dtype),
                mocap_quat=jnp.asarray(row["mocap_quat"], state.data.mocap_quat.dtype),
                qacc_warmstart=jnp.asarray(
                    row["qacc_warmstart"], state.data.qacc_warmstart.dtype
                ),
            )
            info = dict(state.info)
            info["prev_obs"] = jnp.asarray(row["prev_obs"], jnp.float32)
            info["path_length"] = jnp.asarray(row["t"], jnp.int32)
            after = step(
                state.replace(data=data, info=info), jnp.asarray(row["action"])
            )
            gaps.append(abs(float(after.reward) - row["reward"]))
    assert np.median(gaps) < 0.05
    assert max(gaps) < 0.5

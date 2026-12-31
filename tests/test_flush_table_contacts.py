"""The plate-slide puck slides on the table as in C MuJoCo, free of its friction.

Contract (Meta-World 3.1.2 on C MuJoCo 4.1): the puck moves on two slide
joints with its bottom flush with the table top, so its four table contacts
sit at distance exactly 0 and, with no joint along their normal, carry no
force (C 3.10 drops them). One step from Meta-World's own states then moves
hand and puck as C does.

Tolerance: on these states the step's float32 floor is below 1e-7; 1e-5
leaves room for platforms. The bug below is 1e-3: MuJoCo Warp's float32 put
the puck 1.4e-8 m into the table, which turned the table's friction on.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
from one_step import reference_states

TASKS = ["plate-slide-v3"] + [
    pytest.param(t, marks=pytest.mark.slow)
    for t in ("plate-slide-back-v3", "plate-slide-side-v3", "plate-slide-back-side-v3")
]


@pytest.mark.parametrize("task", TASKS)
def test_puck_slides_without_table_friction(task):
    """Catches the puck's flush table contacts given force (one-step hand and
    puck gaps 1.1e-3 and 1.9e-3 on plate-slide-v3, MuJoCo 4.1, before the
    pair was excluded)."""
    (episode,) = reference_states(task, episodes=1, steps=200, every=20, seed=0)
    env = make(task, config=SawyerXYZConfig(partially_observable=False))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    state = reset(jax.random.key(0), jnp.asarray(episode["rand_vec"]))
    gaps = []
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
        after = step(state.replace(data=data, info=info), jnp.asarray(row["action"]))
        # Hand, gripper and objects.
        gaps.append(float(np.abs(np.asarray(after.obs[:18]) - row["obs"][:18]).max()))
    assert max(gaps) < 1e-5, gaps

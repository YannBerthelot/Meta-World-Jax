"""Tasks whose reset depends on Meta-World's second reset_model start where
Meta-World's do.

Meta-World's reset runs reset_model, mj_resetData, reset_model
(sawyer_xyz_env.py:677, gymnasium's mujoco_env.py:180-182). The second
call's hand settle runs with the bodies the first call moved and every joint
back at its model value. Bug caught: settling the hand once, with the bodies
at the model's defaults, on a task where that changes the start.

Oracle: Meta-World's own reset in C MuJoCo (float64), from reset vectors
drawn and frozen as its benchmarks do. The draws tested are those where one
reset_model from the model's defaults starts elsewhere (tools/reset_sequence.py
lists the tasks: on the others it changes nothing, bitwise).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from reset_sequence import model_defaults, single_reset
from task_trace import benchmark_reset, metaworld_env, port_env

LID_QUAT = slice(7, 11)


def _resets(task, part, threshold, n=64):
    """Meta-World's reset vectors and first observations where one
    reset_model would move ``part`` of the observation by over
    ``threshold``, and that part after one reset_model."""
    env, single = metaworld_env(task, 0), metaworld_env(task, 0)
    defaults = model_defaults(single)
    out = []
    for _ in range(n):
        rand_vec, obs = benchmark_reset(env)
        once = single_reset(single, rand_vec, defaults)
        if np.max(np.abs(once[part] - obs[part])) > threshold:
            out.append((rand_vec, obs, once))
    return [np.stack(x) for x in zip(*out)]


def _port_obs(task, vecs):
    keys = jax.random.split(jax.random.key(0), len(vecs))
    state = jax.jit(jax.vmap(port_env(task).reset))(keys, jnp.asarray(vecs))
    return np.asarray(state.obs, dtype=np.float64)


@pytest.mark.parametrize("task", ["handle-press-side-v3", "handle-pull-side-v3"])
def test_hand_starts_where_metaworlds_box_stops_it(task):
    """The box drawn near the hand stops the gripper on the handle while the
    second settle runs (2 of 64 draws move the hand by over 1e-3, up to
    1.5e-3). Settled as Meta-World does, the port's first observation is
    within 2.2e-4 there (float32 Warp after 250 substeps; elsewhere 1.5e-4);
    settled once, 1.1e-3 to 1.5e-3."""
    vecs, obs, _ = _resets(task, slice(0, 3), 1e-3)
    gap = np.max(np.abs(_port_obs(task, vecs) - obs), axis=1)
    assert gap.max() < 5e-4, gap


def test_box_close_lid_starts_where_metaworlds_box_tilts_it():
    """The box, moved under the lid back at its model pose, tilts the lid in
    every reset and knocks it over in some (C, 64 draws: quaternion moved
    by over 1e-3 in 22, by 0.18 in 3); _set_obj_xyz restores only the lid's
    position. Settled once, the port's lid starts untilted: median gap 1.2e-3,
    0.18 on the knocked ones. Settled as Meta-World does: median 5.8e-7; the
    knocked lids up to 4.5e-3 (a deep overlap in float32)."""
    vecs, obs, once = _resets("box-close-v3", LID_QUAT, 1e-3)
    knocked = np.max(np.abs(once[:, LID_QUAT] - obs[:, LID_QUAT]), axis=1) > 0.05
    assert knocked.any()
    port = _port_obs("box-close-v3", vecs)
    gap = np.max(np.abs(port[:, LID_QUAT] - obs[:, LID_QUAT]), axis=1)
    assert np.median(gap) < 1e-4 and gap.max() < 2e-2, gap


def test_box_close_lid_starts_at_rest_where_it_is_placed():
    """Meta-World's box-close reset_model steps with the box moved, then
    places the lid (sawyer_box_close_v3.py:124-126; _set_obj_xyz sets
    qpos[9:12] and zeroes qvel[9:15]), so the episode starts with the lid at
    rest at (x, y) of the reset vector and z = 0.02. Bug caught: placing the
    lid before the steps, which started it moving: up to 3.5e-3 away."""
    env = metaworld_env("box-close-v3", 0)
    vecs = np.stack([benchmark_reset(env)[0] for _ in range(8)])
    keys = jax.random.split(jax.random.key(0), len(vecs))
    state = jax.jit(jax.vmap(port_env("box-close-v3").reset))(keys, jnp.asarray(vecs))
    placed = np.column_stack([vecs[:, :2], np.full(len(vecs), 0.02)])
    np.testing.assert_allclose(state.data.qpos[:, 9:12], placed, atol=1e-6)
    np.testing.assert_array_equal(state.data.qvel[:, 9:15], 0.0)

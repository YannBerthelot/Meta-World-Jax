"""Fixed geometry stands where Meta-World's simulation puts it after a reset.

Many tasks place a body welded to the world at reset (a shelf, a cabinet, a
peg's box). What counts is where Meta-World's simulation then has it, not
what its reset code meant: plate-slide-back-v3 and plate-slide-side-v3 write
their cabinet's position into data.xpos, which the next forward pass
recomputes from the model, so the cabinet never moves. Given Meta-World's
reset vector, every geom of a body welded to the world must stand where C
MuJoCo's forward pass on Meta-World's model, after its reset, puts it.

Tolerance 1e-6 m: positions are about 1 m from the origin, where float32 is
exact to 1.2e-7 m; the worst gap measured on the 50 tasks is 6.6e-8 m. The
plate-slide family, and door-close-v3 in a batch, run by default; the rest
are in the slow tier.
"""

import copy

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from metaworld_mjx import make
from metaworld_mjx.env_dict import ENV_CLS_MAP
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

DEFAULT = {
    "plate-slide-v3",
    "plate-slide-back-v3",
    "plate-slide-side-v3",
    "plate-slide-back-side-v3",
}
TASKS = [
    task if task in DEFAULT else pytest.param(task, marks=pytest.mark.slow)
    for task in ENV_CLS_MAP
]


def metaworld_after_resets(task: str, episodes: int = 1):
    """Meta-World's model and data after each of ``episodes`` benchmark-style
    resets, with the reset vectors."""
    import metaworld.env_dict as env_dict

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(0)
    resets = []
    for _ in range(episodes):
        env._freeze_rand_vec = False
        env.reset()
        rand_vec = env._last_rand_vec.copy()
        env._freeze_rand_vec = True
        env.reset()
        model = copy.deepcopy(env.model)
        data = mujoco.MjData(model)
        data.qpos[:] = env.data.qpos
        data.mocap_pos[:] = env.data.mocap_pos
        data.mocap_quat[:] = env.data.mocap_quat
        mujoco.mj_forward(model, data)
        resets.append((model, data, rand_vec))
    return resets


def metaworld_after_reset(task: str):
    """Meta-World's model and data after a benchmark-style reset."""
    return metaworld_after_resets(task)[0]


def _fixed_geoms(model: mujoco.MjModel) -> list[int]:
    return [
        g for g in range(model.ngeom) if model.body_weldid[model.geom_bodyid[g]] == 0
    ]


@pytest.mark.parametrize("task", TASKS)
def test_fixed_geometry_stands_where_metaworld_simulates_it(task):
    """Catches a reset that moves (or fails to move) a body welded to the
    world: plate-slide-back-v3's cabinet stood 25 cm from Meta-World's."""
    model, data, rand_vec = metaworld_after_reset(task)
    env = make(task, config=SawyerXYZConfig(partially_observable=False))
    state = jax.jit(env.reset)(jax.random.key(0), jnp.asarray(rand_vec))
    fixed = _fixed_geoms(model)
    port = np.asarray(state.data.geom_xpos)[fixed]
    np.testing.assert_allclose(port, data.geom_xpos[fixed], atol=1e-6, rtol=0)


BATCH_TASKS = [
    task if task == "door-close-v3" else pytest.param(task, marks=pytest.mark.slow)
    for task in ENV_CLS_MAP
]


@pytest.mark.parametrize("task", BATCH_TASKS)
def test_fixed_geometry_stands_where_metaworld_simulates_it_in_a_batch(task):
    """Catches fixed geometry placed in reduced precision when resets are
    vmapped, as training and the tools run them: a GPU multiplying float32
    matrices in TF32 put door-close-v3's safe up to 0.24 mm from Meta-World's
    in 8 worlds, where one reset alone was exact. A CPU multiplies in float32,
    so only a GPU can show this failure."""
    resets = metaworld_after_resets(task, episodes=8)
    env = make(task, config=SawyerXYZConfig(partially_observable=False))
    keys = jax.random.split(jax.random.key(0), len(resets))
    rand_vecs = jnp.asarray(np.stack([rand_vec for _, _, rand_vec in resets]))
    state = jax.jit(jax.vmap(env.reset))(keys, rand_vecs)
    fixed = _fixed_geoms(resets[0][0])
    port = np.asarray(state.data.geom_xpos)[:, fixed]
    expected = np.stack([data.geom_xpos[fixed] for _, data, _ in resets])
    np.testing.assert_allclose(port, expected, atol=1e-6, rtol=0)

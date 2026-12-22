"""disassemble-v3 starts with the nut where Meta-World's reset leaves it.

Contract (Meta-World 3, sawyer_xyz_env.py reset and
sawyer_disassemble_peg_v3.py reset_model): given a reset vector, frozen as the
benchmarks freeze it, the nut starts at the vector's position with the
orientation it has after Meta-World's reset. That reset runs reset_model
twice with mj_resetData between, and the second hand reset runs with the nut
at its model position and the peg already moved: where they overlap, the peg
knocks the nut, which keeps its new orientation.

Expected values come from Meta-World's own reset, run here in C MuJoCo.
"Knocked" means the nut's quaternion is more than 0.05 from its model value
(Meta-World's untouched resets read at most 0.007, its knocked ones from 0.01
to 1.6; on Warp the knocked orientation itself differs from C's, the overlap
being deep). A nut left untouched agrees within 1e-3 (gaps measured: 1e-7;
float32 resolves a unit quaternion to 1e-7).
"""

import jax
import jax.numpy as jnp
import numpy as np

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

TASK = "disassemble-v3"
NUT_QUAT = slice(7, 11)
KNOCKED = 0.05


def metaworld_resets(episodes: int):
    """Meta-World's reset vectors and first observations, benchmark-style."""
    from metaworld import env_dict

    env = env_dict.ALL_V3_ENVIRONMENTS[TASK]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(0)
    vectors, observations = [], []
    for _ in range(episodes):
        env._freeze_rand_vec = False
        env.reset()
        env._freeze_rand_vec = True
        obs, _ = env.reset()
        vectors.append(env._last_rand_vec.copy())
        observations.append(obs)
    return np.array(vectors), np.array(observations), env.init_qpos[12:16].copy()


def test_reset_knocks_the_nut_where_metaworld_does():
    """Catches a single reset on disassemble-v3: the nut always started
    unturned, where Meta-World's peg knocks it in about 38% of resets (on
    Meta-World's expert, 256 of 256 successes against its 241 of 256)."""
    vectors, reference, nut_quat0 = metaworld_resets(8)
    env = make(TASK, config=SawyerXYZConfig(partially_observable=False))
    reset = jax.jit(env.reset)

    port = np.array(
        [np.asarray(reset(jax.random.key(0), jnp.asarray(v)).obs) for v in vectors]
    )

    def turned(obs):
        return np.linalg.norm(obs[:, NUT_QUAT] - nut_quat0, axis=1)

    knocked = turned(reference) > KNOCKED
    assert knocked.any() and not knocked.all()  # the 8 resets test both cases
    np.testing.assert_array_equal(turned(port) > KNOCKED, knocked)
    np.testing.assert_allclose(
        port[~knocked][:, NUT_QUAT], reference[~knocked][:, NUT_QUAT], atol=1e-3
    )

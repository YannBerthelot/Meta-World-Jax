"""SawyerXYZConfig(deterministic=True): a GPU run repeats bit for bit.

Contract (MuJoCo Warp 4.1, DeterminismType.ALL, and the owner's pilot
mj41/det_pilot.py): with the same inputs, two runs of a task give the same
state to the bit. Without it, MuJoCo Warp on a GPU orders contacts and sums
with float atomics as threads finish, and runs differ (push-v3, 16 worlds:
from the first step). On a CPU Warp runs one thread a world and repeats
anyway, so the test needs a GPU and is skipped without one.
"""

import hashlib

import jax
import numpy as np
import pytest

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

WORLDS, STEPS = 16, 100

pytestmark = pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="GPU nondeterminism needs a GPU"
)


def run(env) -> str:
    """The final state's hash after STEPS random actions in WORLDS worlds."""
    keys = jax.random.split(jax.random.key(0), WORLDS)
    actions = jax.random.uniform(
        jax.random.key(1), (STEPS, WORLDS, env.action_size), minval=-1, maxval=1
    )

    @jax.jit
    def rollout(keys, actions):
        state = jax.vmap(env.reset)(keys)
        state, _ = jax.lax.scan(
            lambda s, a: (jax.vmap(env.step)(s, a), None), state, actions
        )
        return state.data.qpos, state.data.qvel

    qpos, qvel = jax.block_until_ready(rollout(keys, actions))
    return hashlib.sha256(
        np.asarray(qpos).tobytes() + np.asarray(qvel).tobytes()
    ).hexdigest()


def test_deterministic_runs_repeat_bitwise():
    """Catches the flag not reaching MuJoCo Warp (or a Warp release that
    ignores it): push-v3's two runs then differ in their final state."""
    env = make(
        "push-v3", config=SawyerXYZConfig(deterministic=True, naconmax=96 * WORLDS)
    )
    assert run(env) == run(env)

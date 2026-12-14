"""A step that runs out of MuJoCo Warp's room stops with an error.

MuJoCo Warp gives all vmapped environments one buffer of ``naconmax`` contact
slots and each environment ``njmax`` constraint rows, and drops what does not
fit without a word: the physics goes on without those contacts. pick-place-v3
holds about one contact per environment at rest (the puck on the table) and
some 24 constraint rows, so the rooms below are too small for four of them.
"""

import jax
import jax.numpy as jnp
import pytest

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

WORLDS = 4


def run(**room) -> None:
    env = make("pick-place-v3", config=SawyerXYZConfig(**room))
    state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.key(0), WORLDS))
    state = jax.jit(jax.vmap(env.step))(state, jnp.zeros((WORLDS, 4)))
    jax.block_until_ready(state.obs)


def test_contacts_beyond_the_shared_buffer_stop_the_run():
    """Catches Warp's silent contact drop going unreported when many
    environments are vmapped against a buffer sized for few."""
    with pytest.raises(jax.errors.JaxRuntimeError, match="dropped contacts"):
        run(naconmax=WORLDS // 2)


def test_constraint_rows_beyond_an_environments_room_stop_the_run():
    """Catches a check that reads the contacts but not the constraint rows."""
    with pytest.raises(jax.errors.JaxRuntimeError, match="dropped constraints"):
        run(njmax=4)

"""door-lock-v3 and door-unlock-v3 settle the hand with the door placed, as
Meta-World's reset does.

Meta-World's reset runs reset_model twice; the second settles the hand with
the door where the first moved it, and a door drawn near y = 0.80 stops the
hand on its lock (init_tcp up to 2.6 cm back, a quarter of the draws). The
bug this catches: settling once, with the door at the model's default, so
the episode starts with the hand where Meta-World's never is. The oracle is
Meta-World's reset; the draws tested are those where one reset_model gives
another hand than Meta-World's two (by over 5 mm). Tolerance 2.5 mm: with the
hand settled against the lock, float32 Warp and the zeroed 1 mm margins
leave it up to 1.4 mm from C MuJoCo's (0.13 mm away from the lock).
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from task_trace import benchmark_reset, metaworld_env, port_env


def _draws_where_the_door_stops_the_hand(task, n=24):
    env, single = metaworld_env(task, 1), metaworld_env(task, 1)
    out = []
    for _ in range(n):
        rand_vec, obs = benchmark_reset(env)
        single._last_rand_vec, single._freeze_rand_vec = np.array(rand_vec), True
        mujoco.mj_resetData(single.model, single.data)
        single.reset_model()
        if np.max(np.abs(single.init_tcp - env.init_tcp)) > 5e-3:
            out.append((rand_vec, obs, env.init_tcp.copy()))
    return out


@pytest.mark.parametrize("task", ["door-lock-v3", "door-unlock-v3"])
def test_hand_starts_where_metaworlds_door_stops_it(task):
    draws = _draws_where_the_door_stops_the_hand(task)
    assert draws, "some draws should put the door against the hand"
    vecs, obs, tcp = (np.stack(x) for x in zip(*draws))
    port = port_env(task)
    keys = jax.random.split(jax.random.key(0), len(draws))
    state = jax.jit(jax.vmap(port.reset))(keys, jnp.asarray(vecs))
    np.testing.assert_allclose(np.asarray(state.info["init_tcp"]), tcp, atol=2.5e-3)
    np.testing.assert_allclose(np.asarray(state.obs)[:, :3], obs[:, :3], atol=2.5e-3)

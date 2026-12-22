"""The goal sites Meta-World's reset writes sit where C MuJoCo puts them.

Contract (Meta-World 3.1.2 on C MuJoCo 3.10): a task's ``reset_model``
writes its goal into ``model.site_pos`` of a site; C MuJoCo then places the
site at its body's pose plus that offset, except a site compiled in its
body's frame (``site_sameframe``), which it places at the body whatever
``site_pos`` says. After the port's reset from Meta-World's reset vector,
and after one step, each such site's ``data.site_xpos`` is Meta-World's.
These sites carry no mass and no contact, and the port's goal comes from its
reset state, so a misplaced site changes no physics and no reward: only what
a renderer, or a user reading ``site_xpos``, sees.

Tolerance: the sites sit on static bodies at positions computed from the
reset vector, so float32 rounding of coordinates below 2 m (2.4e-7) bounds
the gap; 1e-6 leaves room for a few roundings. The bugs below are 1 mm to
0.8 m.
"""

import copy

import numpy as np
import pytest
from metaworld.env_dict import ALL_V3_ENVIRONMENTS

TOL = 1e-6
#: The tasks whose sites were misplaced, run by default; the rest are slow.
DEFAULT = {"basketball-v3", "soccer-v3", "stick-push-v3", "sweep-v3"}


def _metaworld(task: str):
    """Meta-World after a benchmark reset (seed 0), its model as compiled,
    and the reset vector."""
    env = ALL_V3_ENVIRONMENTS[task]()
    built = copy.copy(env.model)
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(0)
    env._freeze_rand_vec = False
    env.reset()
    rand_vec = env._last_rand_vec.copy()
    env._freeze_rand_vec = True
    env.reset()
    return env, built, rand_vec


@pytest.mark.parametrize(
    "task",
    [
        t if t in DEFAULT else pytest.param(t, marks=pytest.mark.slow)
        for t in sorted(ALL_V3_ENVIRONMENTS)
    ],
)
def test_goal_sites_are_where_c_mujoco_puts_them(task):
    """soccer-v3: the port never wrote the goal into its site (8.7 cm off);
    stick-push-v3: it wrote the goal before taking the insertion's height
    (1 mm low); basketball-v3 and sweep-v3: Meta-World writes world
    coordinates into a same-frame site, which C ignores and Warp applied
    (0.81 and 0.68 m off)."""
    import jax
    import jax.numpy as jnp

    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    env, built, rand_vec = _metaworld(task)
    sites = np.flatnonzero(np.any(built.site_pos != env.model.site_pos, axis=1))
    if sites.size == 0:
        pytest.skip("Meta-World's reset writes no site")
    port = make(task, config=SawyerXYZConfig(partially_observable=False))
    state = jax.jit(port.reset)(jax.random.key(0), jnp.asarray(rand_vec))
    after_reset = env.data.site_xpos[sites].copy()
    env.step(np.zeros(4))
    stepped = jax.jit(port.step)(state, jnp.zeros(4))
    gaps = {
        "reset": np.abs(np.asarray(state.data.site_xpos)[sites] - after_reset),
        "step": np.abs(
            np.asarray(stepped.data.site_xpos)[sites] - env.data.site_xpos[sites]
        ),
    }
    names = [env.model.site(int(s)).name for s in sites]
    worst = {
        k: dict(zip(names, v.max(axis=1).round(7).tolist())) for k, v in gaps.items()
    }
    assert max(v.max() for v in gaps.values()) < TOL, worst

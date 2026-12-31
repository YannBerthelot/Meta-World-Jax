"""Step time with and without the Warp room check (A/B, interleaved in one process).

The unchecked step is the one before d7b8877; both are compiled in this process
and timed in turns, REPEATS times each, so card load affects both alike.

    python tools/room_cost.py TASK WORLDS STEPS REPEATS
"""

import sys
import time

import jax
import numpy as np
from mujoco import mjx

from metaworld_mjx import make, mjx_env
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

task, worlds, steps, repeats = (
    sys.argv[1],
    int(sys.argv[2]),
    int(sys.argv[3]),
    int(sys.argv[4]),
)
checked_step = mjx_env.step


def unchecked_step(model, data, ctrl, n_substeps=1):  # the step before the check
    def single_step(carry, _):
        return mjx.step(model, carry.replace(ctrl=ctrl)), None

    return jax.lax.scan(single_step, data, None, length=n_substeps)[0]


def build(step_fn):
    mjx_env.step = step_fn
    env = make(
        task, config=SawyerXYZConfig(partially_observable=False, naconmax=worlds * 64)
    )
    reset = jax.jit(jax.vmap(env.reset))

    def rollout(state, actions):
        return jax.lax.scan(
            lambda s, a: (jax.vmap(env.step)(s, a), None), state, actions
        )[0]

    return reset, jax.jit(rollout)


variants = {"checked": build(checked_step), "unchecked": build(unchecked_step)}
actions = jax.random.uniform(jax.random.key(1), (steps, worlds, 4), minval=-1, maxval=1)
states = {}
for name, (reset, rollout) in variants.items():
    states[name] = reset(jax.random.split(jax.random.key(0), worlds))
    jax.block_until_ready(rollout(states[name], actions).obs)  # compile
times = {name: [] for name in variants}
for _ in range(repeats):
    for name, (reset, rollout) in variants.items():
        start = time.perf_counter()
        jax.block_until_ready(rollout(states[name], actions).obs)
        times[name].append((time.perf_counter() - start) / steps * 1e3)
out = {name: np.median(t) for name, t in times.items()}
print(
    jax.devices()[0],
    task,
    f"worlds {worlds}",
    {k: f"{v:.3f} ms/step" for k, v in out.items()},
    f"cost {100 * (out['checked'] / out['unchecked'] - 1):+.1f}%",
    {k: [round(x, 3) for x in v] for k, v in times.items()},
)

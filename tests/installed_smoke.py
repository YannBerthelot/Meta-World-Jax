"""One step through each public entry point, as the release's installed-package
gate runs it against the built wheel (not collected by pytest):

    python tests/installed_smoke.py              # make, an MT1 vector environment
    python tests/installed_smoke.py playground   # and PlaygroundTask

Catches a wheel whose entry points do not import or step (a module or model
file left out, an extra's import broken).
"""

import sys

import jax
import jax.numpy as jnp

import metaworld_mjx


def main(extras: list[str]) -> None:
    env = metaworld_mjx.make("reach-v3")
    state = env.step(env.reset(jax.random.key(0)), jnp.zeros(env.action_size))
    assert state.obs.shape == (39,), state.obs.shape

    tasks = metaworld_mjx.MT1("pick-place-v3", seed=0).train_tasks
    rand_vecs = metaworld_mjx.rand_vecs_for_env(tasks, "pick-place-v3")
    vector = metaworld_mjx.VectorEnv("pick-place-v3", rand_vecs, num_envs=2)
    state = vector.step(vector.reset(jax.random.key(0)), jnp.zeros((2, 4)))
    assert state.obs.shape == (2, 39), state.obs.shape

    if "playground" in extras:
        from metaworld_mjx.playground import PlaygroundTask

        task = PlaygroundTask(metaworld_mjx.MT1("reach-v3", seed=0).train_tasks)
        state = task.step(task.reset(jax.random.key(0)), jnp.zeros(task.action_size))
        assert state.obs.shape[-1] == task.observation_size, state.obs.shape
    print("entry points step:", ["make", "VectorEnv", *extras])


if __name__ == "__main__":
    main(sys.argv[1:])

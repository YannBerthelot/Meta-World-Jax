"""Whether MuJoCo Warp repeats itself: one program, the same inputs, twice.

A training run on metaworld-mjx can be checked exactly (tools/split_check.sh:
a run cut and resumed is the run never cut) only where the physics gives the
same numbers for the same inputs. This plays --worlds episodes of
PlaygroundTask side by side (vmapped, one shared contact buffer, as training
and evaluation do) from fixed reset keys, with uniform random actions from a
fixed key, for --steps steps, --repeats times in one process (one compiled
program). A row per task and world count records whether every repeat's joint
positions matched the first's bitwise at every step, the first step at which
one differs, the worlds differing at the end, the largest difference, and a
digest per repeat: the digests of two invocations compare two processes.
Nothing here is compared to Meta-World.

    python tools/repeat.py --tasks reach-v3 push-v3 --worlds 1 16 --out repeat.jsonl
"""

import argparse
import hashlib
import json
import os
import time

import jax
import numpy as np

from checkout import committed
from same_policy import _environment


def rollout(env, worlds: int, steps: int):
    reset, step = jax.vmap(env.reset), jax.vmap(env.step)

    @jax.jit
    def run(key):
        starts, draws = jax.random.split(key)
        state = reset(jax.random.split(starts, worlds))
        shape = (steps, worlds, env.action_size)
        actions = jax.random.uniform(draws, shape, minval=-1.0, maxval=1.0)

        def body(state, action):
            state = step(state, action)
            return state, state.data.qpos

        return jax.lax.scan(body, state, actions)[1]

    return run


def compare(task: str, worlds: int, args) -> dict:
    from metaworld_mjx import MT1
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
    from metaworld_mjx.playground import PlaygroundTask

    config = SawyerXYZConfig(deterministic=args.deterministic)
    # A Task carries no config: MT1's draws the goals, PlaygroundTask's builds
    # the model, so both get it.
    env = PlaygroundTask(MT1(task, seed=0, config=config).train_tasks, config)
    run = rollout(env, worlds, args.steps)
    key = jax.random.PRNGKey(args.seed)
    began = time.time()
    runs = [np.asarray(run(key)) for _ in range(args.repeats)]  # (steps, worlds, nq)
    first, differs = runs[0], np.zeros(args.steps, bool)
    for other in runs[1:]:
        differs |= np.any(other != first, axis=(1, 2))
    gaps = [np.abs(other - first) for other in runs[1:]]
    return {
        "task": task,
        "worlds": worlds,
        "steps": args.steps,
        "repeats": args.repeats,
        "seed": args.seed,
        "identical": not differs.any(),
        "first_step_differing": int(np.argmax(differs)) + 1 if differs.any() else None,
        "steps_differing": int(differs.sum()),
        "worlds_differing_at_end": int(
            max((np.any(g[-1] > 0, axis=1).sum() for g in gaps), default=0)
        ),
        "max_qpos_gap": float(max((g.max() for g in gaps), default=0.0)),
        "max_qpos_gap_at_end": float(max((g[-1].max() for g in gaps), default=0.0)),
        "digests": [hashlib.sha256(r.tobytes()).hexdigest()[:16] for r in runs],
        "seconds": round(time.time() - began, 1),
        "deterministic": args.deterministic,
        # What the stepped model holds, so a flag lost on the way shows here.
        "model_determinism": int(env.sawyer.mjx_model.opt._impl.deterministic),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "commit": committed(),
        **_environment(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", nargs="+", default=["reach-v3", "push-v3"])
    parser.add_argument("--worlds", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--deterministic", action="store_true", help="MuJoCo Warp's deterministic mode"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    committed()  # before the run: a refusal costs nothing
    for task in args.tasks:
        for worlds in args.worlds:
            row = compare(task, worlds, args)
            with open(args.out, "a") as file:
                file.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in list(row)[:11]}), flush=True)


if __name__ == "__main__":
    main()

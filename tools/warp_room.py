"""How much of MuJoCo Warp's contact and constraint room each task uses.

MuJoCo Warp gives all the environments stepped at once (vmapped) one contact
buffer of ``naconmax`` slots, and each environment ``njmax`` constraint rows.
What does not fit is dropped, silently: the physics goes on without those
contacts. This tool runs Meta-World's scripted expert in --worlds worlds for
--steps steps, with room to spare, and records the most contacts any one world
held (counted from the buffer's world tags), the most the whole batch held,
and the most constraint rows any world used. Counts are read after each
environment step, that is after its last physics substep.

    python tools/warp_room.py --task pick-place-v3 --worlds 8 --out rows.jsonl
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from same_policy import _commit

#: Room per world while measuring: far above anything a task needs, so that
#: nothing is dropped while counting.
MEASURE_CONTACTS_PER_WORLD = 512


def measure(task: str, worlds: int, steps: int, seed: int) -> dict:
    import metaworld.policies as policies

    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    config = SawyerXYZConfig(
        partially_observable=False,
        naconmax=worlds * MEASURE_CONTACTS_PER_WORLD,
    )
    env = make(task, config=config)
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    policy = policies.ENV_POLICY_MAP[task]()
    state = reset(jax.random.split(jax.random.key(seed), worlds))

    def used(state) -> tuple[int, int, int]:
        impl = state.data._impl
        total = int(np.max(np.asarray(impl.nacon)))
        candidates = int(np.max(np.asarray(impl.ncollision)))
        worldid = np.asarray(impl.contact__worldid).reshape(-1)[:total]
        per_world = np.bincount(worldid, minlength=worlds)
        rows = int(np.max(np.asarray(impl.nefc)))
        return int(per_world.max()), max(total, candidates), rows

    most_world, most_total, most_rows = used(state)
    for _ in range(steps):
        obs = np.asarray(state.obs, dtype=np.float64)
        actions = np.stack([policy.get_action(o) for o in obs]).astype(np.float32)
        state = step(state, jnp.asarray(actions))
        world, total, rows = used(state)
        most_world = max(most_world, world)
        most_total = max(most_total, total)
        most_rows = max(most_rows, rows)
    return {
        "task": task,
        "commit": _commit(),
        "worlds": worlds,
        "steps": steps,
        "seed": seed,
        "device": str(jax.devices()[0]),
        "contacts_per_world_max": most_world,
        "contacts_total_max": most_total,
        "constraint_rows_per_world_max": most_rows,
        "naconmax": config.naconmax,
        "njmax": config.njmax,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", nargs="+", required=True)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="append one JSON line per task")
    arguments = parser.parse_args()
    for task in arguments.task:
        row = measure(task, arguments.worlds, arguments.steps, arguments.seed)
        print(
            f"{task:28s} contacts per world {row['contacts_per_world_max']:3d}"
            f"  batch of {row['worlds']} {row['contacts_total_max']:4d}"
            f"  rows per world {row['constraint_rows_per_world_max']:4d}"
            f" (room {row['njmax']})",
            flush=True,
        )
        if arguments.out:
            with open(arguments.out, "a") as handle:
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

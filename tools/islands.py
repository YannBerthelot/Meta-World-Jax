"""Does C MuJoCo's per-island solve change Meta-World's expert?

mujoco.mjx.put_model sets mjDSBL_ISLAND when mujoco_warp's ENABLE_ISLANDS is
False, so the Warp side never solves per island. This runs Meta-World 3.1.2 on
C MuJoCo with and without that flag, the scripted expert, the same reset draws
on both sides (drawn and frozen as the benchmarks do), paired by episode.

    python tools/islands.py --task push-v3 --out docs/data/islands-push.jsonl

Each row records commit, host and versions.
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
from importlib.metadata import version

import numpy as np

from checkout import committed


def run(task, island_off, episodes, steps, seed):
    import mujoco
    from metaworld import env_dict, policies

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    if island_off:
        env.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ISLAND)
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._freeze_rand_vec = False
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(seed)
    policy = policies.ENV_POLICY_MAP[task]()
    returns, first = np.zeros(episodes), np.full(episodes, np.nan)
    for e in range(episodes):
        env._freeze_rand_vec = False
        env.reset()
        env._freeze_rand_vec = True
        obs, _ = env.reset()
        for t in range(steps):
            obs, r, _, _, info = env.step(policy.get_action(obs))
            returns[e] += r
            if info["success"] and np.isnan(first[e]):
                first[e] = t
    return returns, first


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    a = parser.parse_args()
    commit = committed()  # before the run: a refusal costs nothing
    import mujoco

    for task in a.task:
        on, f_on = run(task, False, a.episodes, a.steps, a.seed)
        off, f_off = run(task, True, a.episodes, a.steps, a.seed)
        same = int(np.sum(np.abs(off - on) < 1e-9))
        row = {
            "task": task,
            "episodes": a.episodes,
            "steps": a.steps,
            "seed": a.seed,
            "return_islands": float(on.mean()),
            "return_no_islands": float(off.mean()),
            "successes_islands": int(np.isfinite(f_on).sum()),
            "successes_no_islands": int(np.isfinite(f_off).sum()),
            "median_steps_islands": float(np.nanmedian(f_on)),
            "median_steps_no_islands": float(np.nanmedian(f_off)),
            "bit_identical_episodes": same,
            "mujoco": mujoco.__version__,
            "metaworld_version": version("metaworld"),
            "python": platform.python_version(),
            "host": socket.gethostname(),
            "commit": commit,
        }
        print(
            f"{task}: return {row['return_islands']:.1f} -> {row['return_no_islands']:.1f},"
            f" successes {row['successes_islands']} -> {row['successes_no_islands']},"
            f" median steps {row['median_steps_islands']:.0f} -> {row['median_steps_no_islands']:.0f};"
            f" {same} of {a.episodes} episodes bit-identical",
            flush=True,
        )
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

"""Meta-World's reset against one reset_model, in C MuJoCo (float64).

Meta-World's reset runs reset_model, mj_resetData, reset_model
(sawyer_xyz_env.py:677, gymnasium's mujoco_env.py:180-182). From N reset
vectors, drawn and frozen as Meta-World's benchmarks do, each task's reset is
compared with

  single:   one reset_model, the model at its defaults (the port's reset
            without the double reset);
  nosettle: both calls, with the first call's hand settle skipped (an
            mj_forward in its place), as the port's double reset runs.

Compared: joint positions and velocities, the first observation (without its
previous-observation half) and the initial values (goal, init_tcp, ...).
Reported per task: the draws differing by over 1e-6 and 1e-3, the largest
gap and where it is.

    python tools/reset_sequence.py --draws 64 [--task door-lock-v3 ...]
"""

from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np

from task_trace import benchmark_reset, initial_values, metaworld_env

# The model fields Meta-World's reset_model edits (body and site positions).
EDITED = ("body_pos", "site_pos")


def model_defaults(env) -> dict:
    return {k: getattr(env.model, k).copy() for k in EDITED}


def single_reset(env, rand_vec, defaults: dict):
    """One reset_model from the model's defaults and mj_resetData's data."""
    for k, v in defaults.items():
        getattr(env.model, k)[:] = v
    mujoco.mj_resetData(env.model, env.data)
    env._last_rand_vec = np.array(rand_vec, dtype=np.float64)
    env._freeze_rand_vec = True
    env.curr_path_length = 0
    return env.reset_model()


def nosettle_reset(env, rand_vec, defaults: dict):
    """Meta-World's two calls, the first without its hand settle."""
    settle = env._reset_hand

    def forward_only(*_args, **_kwargs):
        mujoco.mj_forward(env.model, env.data)
        env.init_tcp = env.tcp_center

    env._reset_hand = forward_only
    try:
        single_reset(env, rand_vec, defaults)
    finally:
        env._reset_hand = settle
    mujoco.mj_resetData(env.model, env.data)
    return env.reset_model()


def reset_state(env, obs) -> dict:
    obs = np.asarray(obs, dtype=np.float64)
    out = {
        "qpos": env.data.qpos.copy(),
        "qvel": env.data.qvel.copy(),
        "obs": np.concatenate([obs[:18], obs[36:]]),
    }
    out |= {k: np.atleast_1d(v) for k, v in initial_values(env).items()}
    return out


def compare(task: str, draws: int, seed: int) -> dict:
    reference = metaworld_env(task, seed)
    others = {name: metaworld_env(task, seed) for name in ("single", "nosettle")}
    defaults = {name: model_defaults(env) for name, env in others.items()}
    gaps = {name: [] for name in others}
    for _ in range(draws):
        rand_vec, obs = benchmark_reset(reference)
        expected = reset_state(reference, obs)
        for name, env in others.items():
            run = single_reset if name == "single" else nosettle_reset
            got = reset_state(env, run(env, rand_vec, defaults[name]))
            gaps[name].append(
                {k: float(np.max(np.abs(got[k] - expected[k]))) for k in expected}
            )
    row = {"task": task, "draws": draws, "seed": seed}
    for name, rows in gaps.items():
        worst = np.array([max(r.values()) for r in rows])
        i = int(worst.argmax())
        row[name] = {
            "differ_1e-6": int((worst > 1e-6).sum()),
            "differ_1e-3": int((worst > 1e-3).sum()),
            "max": float(worst[i]),
            "where": max(rows[i], key=rows[i].get),
            "obs_max": max(r["obs"] for r in rows),
        }
    return row


def main() -> None:
    from metaworld import env_dict

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--task", nargs="+", default=sorted(env_dict.ALL_V3_ENVIRONMENTS)
    )
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args()
    for task in args.task:
        row = compare(task, args.draws, args.seed)
        print(json.dumps(row), flush=True)
        if args.out:
            with open(args.out, "a") as handle:
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

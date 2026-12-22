"""How fast metaworld-mjx's trajectories separate from Meta-World's, open loop.

Both sides start from the same state and play the same actions, whatever
they observe: either the actions Meta-World's scripted expert takes on
Meta-World's side (replayed unchanged on metaworld-mjx), or uniform random
actions from a fixed seed. The start is Meta-World's reset from a frozen reset
vector (drawn and frozen as its benchmarks do). metaworld-mjx resets from the
same vector, which places the objects, the goal and the fixed bodies, then
takes Meta-World's state as tools/one_step.py does (joint positions and
velocities, the mocap target, the solver's warm start, the previous
observation), so the two start apart by float32 rounding only.

Along a trajectory with contacts such differences grow, as between any two
MuJoCo builds, so this is a report, not a test. Each step's observation gap
is recorded per part: hand, gripper opening, objects (positions and
quaternions), and the objects' positions alone, in metres. Reported over the
episodes: the median and largest gap at steps 1, 10, 50, 100 and 500, the
first step at which an object's position differs by more than 1 mm and 1 cm
(null: never), and the episodes with a success (at any step) on each side.

    python tools/drift.py --tasks push-v3 reach-v3 --episodes 8 --out drift.jsonl

Rows already in --out (same task, actions, episodes, steps, seed and config)
are skipped, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from checkout import committed
from same_policy import CONFIGS, CONTACTS_PER_WORLD, _environment

#: The parts of the observation compared, by index into its first 18 entries.
PARTS = {
    "hand": [0, 1, 2],
    "gripper": [3],
    "objects": list(range(4, 18)),
    # Positions only: the first object's at 4:7, the second's at 11:14 (zero
    # padding for one object); 7:11 and 14:18 are quaternions, not lengths.
    "object_positions": [4, 5, 6, 11, 12, 13],
}
CHECKPOINTS = (1, 10, 50, 100, 500)
THRESHOLDS = {"1mm": 1e-3, "1cm": 1e-2}
#: Meta-World's state copied into metaworld-mjx at the start.
STATE = ("qpos", "qvel", "mocap_pos", "mocap_quat", "qacc_warmstart")


def first_step_above(gaps: np.ndarray, threshold: float) -> int | None:
    """The first step (1 for the first action's result) whose gap passes
    ``threshold``; None if none does."""
    above = np.flatnonzero(gaps > threshold)
    return int(above[0]) + 1 if above.size else None


def summarise(gaps: dict[str, np.ndarray]) -> dict:
    """gaps: per part, (episodes, steps) of the largest gap at each step."""
    steps = next(iter(gaps.values())).shape[1]
    at_step = {
        str(step): {
            part: {
                "median": float(np.median(gap[:, step - 1])),
                "max": float(gap[:, step - 1].max()),
            }
            for part, gap in gaps.items()
        }
        for step in CHECKPOINTS
        if step <= steps
    }
    first = {}
    for name, threshold in THRESHOLDS.items():
        per_episode = [
            first_step_above(row, threshold) for row in gaps["object_positions"]
        ]
        # An episode that never passes counts as later than any that does.
        median = np.median([np.inf if s is None else s for s in per_episode])
        reached = [s for s in per_episode if s is not None]
        first[name] = {
            "per_episode": per_episode,
            "median": None if np.isinf(median) else float(median),
            "earliest": min(reached) if reached else None,
        }
    return {"gap": at_step, "first_object_step_above": first}


def metaworld_rollouts(
    task: str, actions_from: str, episodes: int, steps: int, seed: int
) -> list[dict]:
    from metaworld import env_dict, policies

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(seed)
    policy = policies.ENV_POLICY_MAP[task]()
    random = np.random.default_rng(seed)
    rollouts = []
    for _ in range(episodes):
        # As Meta-World's benchmarks do: draw the reset vector with an
        # unfrozen reset, freeze it, and reset the episode from it.
        env._freeze_rand_vec = False
        env.reset()
        rand_vec = env._last_rand_vec.copy()
        env._freeze_rand_vec = True
        obs, _ = env.reset()
        start = {name: getattr(env.data, name).copy() for name in STATE}
        start["prev_obs"] = env._prev_obs.copy()
        reset_obs = obs.copy()
        actions = np.zeros((steps, 4), dtype=np.float32)
        observations = np.zeros((steps, obs.size))
        success = False
        for t in range(steps):
            if actions_from == "expert":
                actions[t] = policy.get_action(obs)
            else:
                actions[t] = random.uniform(-1.0, 1.0, 4)
            # Both sides get the same float32 action.
            obs, _, _, _, info = env.step(actions[t])
            observations[t] = obs
            success |= bool(info["success"])
        rollouts.append(
            {
                "rand_vec": rand_vec,
                "reset_obs": reset_obs,
                "start": start,
                "actions": actions,
                "observations": observations,
                "success": success,
            }
        )
    return rollouts


def port_rollouts(
    reset, step, rollouts: list[dict]
) -> tuple[np.ndarray, np.ndarray, float]:
    """metaworld-mjx from Meta-World's starts, under Meta-World's actions:
    observations (episodes, steps, 39), success per episode, reset gap."""

    def stack(key: str) -> np.ndarray:
        return np.stack([r[key] for r in rollouts])

    n = len(rollouts)
    state = reset(
        jax.random.split(jax.random.key(0), n), jnp.asarray(stack("rand_vec"))
    )
    reset_gap = float(
        np.abs(np.asarray(state.obs, np.float64) - stack("reset_obs")).max()
    )
    start = {
        name: np.stack([r["start"][name] for r in rollouts])
        for name in (*STATE, "prev_obs")
    }
    data = state.data.replace(
        **{
            name: jnp.asarray(start[name], getattr(state.data, name).dtype)
            for name in STATE
        }
    )
    info = dict(state.info)
    info["prev_obs"] = jnp.asarray(start["prev_obs"], jnp.float32)
    state = state.replace(data=data, info=info)
    actions = stack("actions")
    observations = np.zeros(actions.shape[:2] + state.obs.shape[-1:])
    success = np.zeros(n, dtype=bool)
    for t in range(actions.shape[1]):
        state = step(state, jnp.asarray(actions[:, t]))
        observations[:, t] = np.asarray(state.obs, np.float64)
        success |= np.asarray(state.metrics["success"]) > 0.5
    return observations, success, reset_gap


def main() -> None:
    from metaworld_mjx.env_dict import ENV_CLS_MAP

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", nargs="+", default=sorted(ENV_CLS_MAP))
    parser.add_argument(
        "--actions",
        nargs="+",
        default=["expert", "random"],
        choices=["expert", "random"],
    )
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default="default", choices=sorted(CONFIGS))
    parser.add_argument("--out", help="append one JSON line per task and actions")
    arguments = parser.parse_args()
    commit = committed()  # before the run: a refusal costs nothing

    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    run = {
        "episodes": arguments.episodes,
        "steps": arguments.steps,
        "seed": arguments.seed,
        "config": arguments.config,
    }
    done = set()
    if arguments.out and os.path.exists(arguments.out):
        with open(arguments.out) as lines:
            for line in lines:
                row = json.loads(line)
                if all(row.get(k) == v for k, v in run.items()):
                    done.add((row["task"], row["actions"]))
    for task in arguments.tasks:
        todo = [a for a in arguments.actions if (task, a) not in done]
        if not todo:
            continue
        config = SawyerXYZConfig(
            partially_observable=False,
            naconmax=max(
                SawyerXYZConfig.naconmax, arguments.episodes * CONTACTS_PER_WORLD
            ),
            **CONFIGS[arguments.config],
        )
        env = make(task, config=config)
        reset = jax.jit(jax.vmap(env.reset))
        step = jax.jit(jax.vmap(env.step))
        for actions_from in todo:
            start = time.time()
            rollouts = metaworld_rollouts(
                task, actions_from, arguments.episodes, arguments.steps, arguments.seed
            )
            observations, success, reset_gap = port_rollouts(reset, step, rollouts)
            reference = np.stack([r["observations"] for r in rollouts])
            gap = np.abs(observations - reference)
            row = {
                "task": task,
                "actions": actions_from,
                **run,
                "commit": commit,
                **_environment(),
                "reset_obs_gap_max": reset_gap,
                **summarise(
                    {part: gap[..., index].max(-1) for part, index in PARTS.items()}
                ),
                "successes": {
                    "metaworld": int(sum(r["success"] for r in rollouts)),
                    "mjx": int(success.sum()),
                },
                "seconds": round(time.time() - start, 1),
            }
            last_step = max(int(s) for s in row["gap"])
            last = row["gap"][str(last_step)]["objects"]
            first = row["first_object_step_above"]
            print(
                f"{task:28s} {actions_from:6s}"
                f" objects gap at step {last_step}: median {last['median']:.1e}"
                f" max {last['max']:.1e}"
                f" | first > 1 mm median {first['1mm']['median']}"
                f" earliest {first['1mm']['earliest']}"
                f" | > 1 cm median {first['1cm']['median']}"
                f" earliest {first['1cm']['earliest']}"
                f" | success {row['successes']['metaworld']}/{row['successes']['mjx']}"
                f" of {arguments.episodes} | {row['seconds']} s",
                flush=True,
            )
            if arguments.out:
                with open(arguments.out, "a") as handle:
                    handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

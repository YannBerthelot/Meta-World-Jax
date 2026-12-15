"""Meta-World's scripted expert on Meta-World and on metaworld-mjx.

The scripted policies in ``metaworld.policies`` reach the states that matter
(grasps, pushes, insertions), where random actions do not. Each side runs the
same deterministic policy for --episodes episodes of --steps steps, from its
own reset draws (each side samples the task's reset distribution with its own
generator, so the episodes are paired by distribution, not one to one). On
Meta-World each vector is drawn and frozen as its benchmarks' tasks are.

Reported per side: the success rate (success at any step, as Meta-World's own
evaluation counts it), the steps to first success, and the return over the
episode. The success rates are compared with a 90% Newcombe interval of their
difference; the verdict is EQUIVALENT when that interval lies within
+-margin, DIFFERENT when it excludes zero, and NOT SHOWN otherwise.

The policies read the goal from the observation, so both sides run fully
observable (goal visible), as Meta-World's MT benchmarks do.

    python tools/same_policy.py --task pick-place-v3 --episodes 64 \
        --config default metaworld --out results.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from checkout import committed

CONFIGS = {
    # make()'s defaults: what a user trains with.
    "default": {},
    # Meta-World's own solver settings (Newton, 50 iterations, 50 line-search
    # iterations, from the model files).
    "metaworld": {
        "solver_iterations": 50,
        "ls_iterations": 50,
    },
    # make()'s defaults with the gripper's 1 mm contact margins zeroed, as
    # metaworld-mjx had them before warp_margins: the A/B of that change.
    "zeroed_margins": {"zero_geom_margins": True},
}


def _environment() -> dict:
    """Where a result ran: the machine, the device and the libraries that
    decide physics. Meta-World's side always runs on the CPU (C MuJoCo)."""
    import socket
    from importlib.metadata import version

    import mujoco
    import warp

    return {
        "host": socket.gethostname(),
        "device": str(jax.devices()[0]),
        "device_kind": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "mujoco": mujoco.__version__,
        "warp": warp.__version__,
        "metaworld": version("metaworld"),
    }


#: Contact slots per world when the tools vmap worlds. MuJoCo Warp gives all
#: of them one buffer; mjx_env.step raises if a step runs out. With the
#: multi-point search and the margins kept, the expert holds up to 64
#: contacts in one world (button-press-v3; tools/warp_room.py): 96 is 1.5
#: times that, as mt_benchmarks sizes its lanes.
CONTACTS_PER_WORLD = 96


def wilson(successes: int, n: int, z: float = 1.645) -> tuple[float, float]:
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def newcombe(s1: int, n1: int, s2: int, n2: int) -> tuple[float, float]:
    """90% interval of p2 - p1 (Newcombe's hybrid score method)."""
    p1, p2 = s1 / n1, s2 / n2
    l1, u1 = wilson(s1, n1)
    l2, u2 = wilson(s2, n2)
    d = p2 - p1
    low = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    high = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return low, high


def summarise(success: np.ndarray, returns: np.ndarray) -> dict:
    """success: (episodes, steps) bool; returns: (episodes,)."""
    solved = success.any(axis=1)
    first = np.where(solved, success.argmax(axis=1) + 1, np.nan)
    return {
        "episodes": int(success.shape[0]),
        "successes": int(solved.sum()),
        "success_rate": float(solved.mean()),
        "steps_to_success_median": float(np.nanmedian(first)) if solved.any() else None,
        "steps_to_success_mean": float(np.nanmean(first)) if solved.any() else None,
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std(ddof=1)) if returns.size > 1 else 0.0,
    }


def paired(a: dict, b: dict) -> dict:
    """b against a episode by episode, both run from the same reset vectors
    (records filled by metaworld_side and mjx_side): episodes whose success
    differs, and the mean return difference with a 90% interval (paired, so
    the spread between reset vectors cancels), relative to a's mean return."""
    sa, sb = a["success"].any(axis=1), b["success"].any(axis=1)
    n = sa.size
    gained, lost = int((sb & ~sa).sum()), int((sa & ~sb).sum())
    rate = (gained - lost) / n
    se = math.sqrt(max(gained + lost - (gained - lost) ** 2 / n, 0.0)) / n
    diff, mean = b["returns"] - a["returns"], a["returns"].mean()
    half = 1.645 * diff.std(ddof=1) / math.sqrt(n)
    return {
        "episodes": n,
        "success_gained": gained,
        "success_lost": lost,
        "success_diff_ci90": [round(rate - 1.645 * se, 4), round(rate + 1.645 * se, 4)],
        "return_diff_ci90": [
            round(float((diff.mean() - half) / mean), 4),
            round(float((diff.mean() + half) / mean), 4),
        ],
        "return_gap_median": float(np.median(np.abs(diff)) / mean),
        "episodes_return_within_1pct": int(
            (np.abs(diff) <= 0.01 * np.abs(a["returns"])).sum()
        ),
    }


def metaworld_side(
    task: str, episodes: int, steps: int, seed: int, after_reset=None, record=None
) -> dict:
    """after_reset(env) -> obs, if given, runs after each reset (tools/fp_floor.py);
    record, if given, gets the episodes' success, returns and reset vectors."""
    import metaworld.env_dict as env_dict
    import metaworld.policies as policies

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    # As set_task does: the observation bounds are a cached property, built
    # partially observable; drop them so the goal is not clipped to zero.
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._freeze_rand_vec = False
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(seed)
    policy = policies.ENV_POLICY_MAP[task]()
    success = np.zeros((episodes, steps), dtype=bool)
    returns = np.zeros(episodes)
    vectors = []
    for episode in range(episodes):
        # As Meta-World's benchmarks do: draw the task's reset vector with an
        # unfrozen reset, freeze it (set_task), and reset the episode from it.
        env._freeze_rand_vec = False
        env.reset()
        env._freeze_rand_vec = True
        vectors.append(env._last_rand_vec.copy())
        obs, _ = env.reset()
        if after_reset is not None:
            obs = after_reset(env)
        for t in range(steps):
            obs, reward, _, _, info = env.step(policy.get_action(obs))
            returns[episode] += reward
            success[episode, t] = bool(info["success"])
    if record is not None:
        record.update(success=success, returns=returns, vectors=np.stack(vectors))
    return summarise(success, returns)


def mjx_side(
    task: str, episodes: int, steps: int, seed: int, overrides: dict,
    rand_vecs=None, record=None,
) -> dict:
    """rand_vecs, if given: the episodes' reset vectors (Meta-World's, for a
    paired run); record, if given, gets the episodes' success and returns."""
    import metaworld.policies as policies

    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    config = SawyerXYZConfig(
        partially_observable=False,
        naconmax=max(SawyerXYZConfig.naconmax, episodes * CONTACTS_PER_WORLD),
        **overrides,
    )
    env = make(task, config=config)
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    policy = policies.ENV_POLICY_MAP[task]()
    keys = jax.random.split(jax.random.key(seed), episodes)
    if rand_vecs is None:
        state = reset(keys)
    else:
        state = reset(keys, jnp.asarray(rand_vecs, dtype=jnp.float32))
    success = np.zeros((episodes, steps), dtype=bool)
    returns = np.zeros(episodes)
    for t in range(steps):
        obs = np.asarray(state.obs, dtype=np.float64)
        actions = np.stack([policy.get_action(o) for o in obs]).astype(np.float32)
        state = step(state, jnp.asarray(actions))
        returns += np.asarray(state.reward, dtype=np.float64)
        success[:, t] = np.asarray(state.metrics["success"]) > 0.5
    if record is not None:
        record.update(success=success, returns=returns)
    return summarise(success, returns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument(
        "--config", nargs="+", default=["default"], choices=sorted(CONFIGS)
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="the port resets from Meta-World's reset vectors, episode by episode",
    )
    parser.add_argument("--out", help="append one JSON line per comparison")
    arguments = parser.parse_args()
    commit = committed()  # before the run: a refusal costs nothing

    start = time.time()
    mw_record = {}
    reference = metaworld_side(
        arguments.task, arguments.episodes, arguments.steps, arguments.seed,
        record=mw_record,
    )
    reference["seconds"] = round(time.time() - start, 1)
    for name in arguments.config:
        start = time.time()
        port_record = {}
        port = mjx_side(
            arguments.task,
            arguments.episodes,
            arguments.steps,
            arguments.seed,
            CONFIGS[name],
            rand_vecs=mw_record["vectors"] if arguments.paired else None,
            record=port_record,
        )
        port["seconds"] = round(time.time() - start, 1)
        low, high = newcombe(
            reference["successes"],
            reference["episodes"],
            port["successes"],
            port["episodes"],
        )
        if -arguments.margin < low and high < arguments.margin:
            verdict = "EQUIVALENT"
        elif low > 0 or high < 0:
            verdict = "DIFFERENT"
        else:
            verdict = "NOT SHOWN"
        row = {
            "task": arguments.task,
            "config": name,
            "commit": commit,
            **_environment(),
            "steps": arguments.steps,
            "seed": arguments.seed,
            "metaworld": reference,
            "mjx": port,
            "success_diff_ci90": [round(low, 4), round(high, 4)],
            "margin": arguments.margin,
            "verdict": verdict,
            "paired": paired(mw_record, port_record) if arguments.paired else None,
        }
        print(
            f"{arguments.task:24s} {name:9s}"
            f" success metaworld {reference['successes']}/{reference['episodes']}"
            f" mjx {port['successes']}/{port['episodes']}"
            f" diff 90% CI [{low:+.3f}, {high:+.3f}] {verdict}"
            f" | steps-to-success median {reference['steps_to_success_median']}"
            f" / {port['steps_to_success_median']}"
            f" | return {reference['return_mean']:.0f} / {port['return_mean']:.0f}",
            flush=True,
        )
        if arguments.out:
            with open(arguments.out, "a") as handle:
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

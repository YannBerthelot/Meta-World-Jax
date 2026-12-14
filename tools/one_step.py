"""One step from Meta-World's own states, on Meta-World and on metaworld-mjx.

Meta-World's scripted expert runs fully observable from a frozen reset vector
(drawn and frozen as Meta-World's benchmarks do);
along its episodes, states are taken every --every steps. Each state is copied
into metaworld-mjx (joint positions and velocities, the mocap target, the
solver's warm start and the previous observation), after metaworld-mjx's own
reset from the same reset vector, which places the objects and the goal. Both
sides then take the expert's action once.

Reported: the reset gap (first observation), and over the states, the largest
and median gaps in the observation (hand, gripper, objects, goal), the
reward, and how often the success flag disagrees. Contacts are in many of
these states: grasps, pushes, insertions.

    python tools/one_step.py --task pick-place-v3 --episodes 4 --every 10
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from same_policy import CONFIGS, _environment

SLICES = {
    "hand": slice(0, 3),
    "gripper": slice(3, 4),
    "objects": slice(4, 18),
    "goal": slice(36, 39),
}


def _commit() -> str:
    """The checked-out commit, recorded with each result (``dirty`` if edited)."""
    import subprocess

    try:
        rev = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True,
            cwd=__file__.rsplit("/", 2)[0],
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        rev = "unknown"
    return rev


def reference_states(task: str, episodes: int, steps: int, every: int, seed: int):
    import metaworld.env_dict as env_dict
    import metaworld.policies as policies

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env._freeze_rand_vec = False
    env.seed(seed)
    policy = policies.ENV_POLICY_MAP[task]()
    episodes_out = []
    for _ in range(episodes):
        # As Meta-World's benchmarks do: a task's reset vector is drawn by an
        # unfrozen reset, then frozen (set_task) and the episode reset from
        # it. An unfrozen reset draws twice (reset_model runs twice) and some
        # tasks then keep values from the first draw (dial-turn's push point).
        env._freeze_rand_vec = False
        env.reset()
        rand_vec = env._last_rand_vec.copy()
        env._freeze_rand_vec = True
        obs, _ = env.reset()
        reset_obs = obs.copy()
        rows = []
        for t in range(steps):
            action = policy.get_action(obs)
            if t % every == 0:
                before = {
                    "t": t,
                    "qpos": env.data.qpos.copy(),
                    "qvel": env.data.qvel.copy(),
                    "mocap_pos": env.data.mocap_pos.copy(),
                    "mocap_quat": env.data.mocap_quat.copy(),
                    "qacc_warmstart": env.data.qacc_warmstart.copy(),
                    "prev_obs": env._prev_obs.copy(),
                    "action": np.asarray(action, dtype=np.float32),
                }
            obs, reward, _, _, info = env.step(action)
            if t % every == 0:
                before.update(
                    obs=obs.copy(), reward=float(reward), success=float(info["success"])
                )
                rows.append(before)
        episodes_out.append({"rand_vec": rand_vec, "reset_obs": reset_obs, "rows": rows})
    return episodes_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--config", nargs="+", default=["default"], choices=sorted(CONFIGS)
    )
    parser.add_argument("--out")
    arguments = parser.parse_args()

    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    reference = reference_states(
        arguments.task,
        arguments.episodes,
        arguments.steps,
        arguments.every,
        arguments.seed,
    )
    for name in arguments.config:
        env = make(
            arguments.task,
            config=SawyerXYZConfig(partially_observable=False, **CONFIGS[name]),
        )
        reset = jax.jit(env.reset)
        step = jax.jit(env.step)
        reset_gaps, gaps, reward_gaps, success_flips, n = [], [], [], 0, 0
        for episode in reference:
            state = reset(jax.random.key(0), jnp.asarray(episode["rand_vec"]))
            reset_gaps.append(
                float(np.max(np.abs(np.asarray(state.obs) - episode["reset_obs"])))
            )
            for row in episode["rows"]:
                data = state.data.replace(
                    qpos=jnp.asarray(row["qpos"], state.data.qpos.dtype),
                    qvel=jnp.asarray(row["qvel"], state.data.qvel.dtype),
                    mocap_pos=jnp.asarray(row["mocap_pos"], state.data.mocap_pos.dtype),
                    mocap_quat=jnp.asarray(
                        row["mocap_quat"], state.data.mocap_quat.dtype
                    ),
                    qacc_warmstart=jnp.asarray(
                        row["qacc_warmstart"], state.data.qacc_warmstart.dtype
                    ),
                )
                info = dict(state.info)
                info["prev_obs"] = jnp.asarray(row["prev_obs"], jnp.float32)
                info["path_length"] = jnp.asarray(row["t"], jnp.int32)
                after = step(state.replace(data=data, info=info), jnp.asarray(row["action"]))
                gap = np.abs(np.asarray(after.obs, dtype=np.float64) - row["obs"])
                gaps.append({k: float(gap[s].max()) for k, s in SLICES.items()})
                reward_gaps.append(abs(float(after.reward) - row["reward"]))
                success_flips += int((float(after.metrics["success"]) > 0.5) != (row["success"] > 0.5))
                n += 1
        summary = {
            "task": arguments.task,
            "config": name,
            "commit": _commit(),
            **_environment(),
            "states": n,
            "reset_obs_gap_max": max(reset_gaps),
            "obs_gap_max": {k: max(g[k] for g in gaps) for k in SLICES},
            "obs_gap_median": {k: float(np.median([g[k] for g in gaps])) for k in SLICES},
            "reward_gap_max": max(reward_gaps),
            "reward_gap_median": float(np.median(reward_gaps)),
            "success_disagreements": success_flips,
        }
        print(
            f"{arguments.task:24s} {name:9s} states {n:4d}"
            f"  reset gap {summary['reset_obs_gap_max']:.1e}"
            f"  obs gap max hand {summary['obs_gap_max']['hand']:.1e}"
            f" objects {summary['obs_gap_max']['objects']:.1e}"
            f" goal {summary['obs_gap_max']['goal']:.1e}"
            f" (median objects {summary['obs_gap_median']['objects']:.1e})"
            f"  reward gap max {summary['reward_gap_max']:.2e}"
            f" median {summary['reward_gap_median']:.1e}"
            f"  success disagreements {success_flips}/{n}",
            flush=True,
        )
        if arguments.out:
            with open(arguments.out, "a") as handle:
                handle.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()

"""Contacts geom pair by geom pair: C MuJoCo against MuJoCo Warp.

Along Meta-World's scripted expert (fully observable, a frozen reset vector
per episode, as one_step.py), every --every steps the state's configuration
(joint positions and the mocap target) is given to both simulators, which
run collision detection on it: C MuJoCo on Meta-World's model with its geom
margins zeroed (MuJoCo Warp refuses margins here, docs/differences.md), and
MuJoCo Warp through metaworld-mjx, reset from the same vector. Contacts are
grouped by geom pair, and each pair that touches on either side gets a row:

- states where it touches in C, in Warp, and in only one of them;
- the mean number of contact points while it touches, on each side;
- where both touch: the largest gap in the deepest point's depth, and the
  largest angle between the two sides' mean contact normals.

A pair that never touches along the expert's episodes is not tested.

    python tools/contact_pairs.py --task push-v3 --episodes 4 --out rows.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from same_policy import _commit, _environment


def _geom_label(model: mujoco.MjModel, geom: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
    if name:
        return name
    body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom])
    return f"{body or 'world'}/geom{geom}"


def _by_pair(geoms, dists, normals) -> dict:
    """Contacts as {(g1, g2): (depths, normals)}, g1 < g2, normals from g1."""
    pairs = defaultdict(lambda: ([], []))
    for (g1, g2), dist, normal in zip(geoms, dists, normals, strict=True):
        if g1 > g2:
            g1, g2, normal = g2, g1, -normal
        pairs[(int(g1), int(g2))][0].append(float(dist))
        pairs[(int(g1), int(g2))][1].append(np.asarray(normal, dtype=np.float64))
    return pairs


def audit(task: str, episodes: int, steps: int, every: int, seed: int) -> list[dict]:
    import metaworld.env_dict as env_dict
    import metaworld.policies as policies

    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(seed)
    policy = policies.ENV_POLICY_MAP[task]()
    port = make(task, config=SawyerXYZConfig(partially_observable=False))
    reset = jax.jit(port.reset)
    forward = jax.jit(mjx.forward)

    stats = defaultdict(
        lambda: {
            "c": 0,
            "warp": 0,
            "c_only": 0,
            "warp_only": 0,
            "points_c": [],
            "points_warp": [],
            "depth_gap": [],
            "angle": [],
        }
    )
    states = 0
    for _ in range(episodes):
        env._freeze_rand_vec = False
        env.reset()
        rand_vec = env._last_rand_vec.copy()
        env._freeze_rand_vec = True
        obs, _ = env.reset()
        # Meta-World's reset moves bodies in its model (shelves, pegs): copy it
        # now, so C sees this episode's layout.
        c_model = copy.deepcopy(env.model)
        c_model.geom_margin[:] = 0.0
        c_data = mujoco.MjData(c_model)
        state = reset(jax.random.key(0), jnp.asarray(rand_vec))
        for t in range(steps):
            if t % every == 0:
                c_data.qpos[:] = env.data.qpos
                c_data.mocap_pos[:] = env.data.mocap_pos
                c_data.mocap_quat[:] = env.data.mocap_quat
                mujoco.mj_forward(c_model, c_data)
                found = c_data.contact[: c_data.ncon]
                c = _by_pair(
                    [(k.geom1, k.geom2) for k in found],
                    [k.dist for k in found],
                    [k.frame[:3] for k in found],
                )
                data = state.data.replace(
                    qpos=jnp.asarray(env.data.qpos, state.data.qpos.dtype),
                    mocap_pos=jnp.asarray(env.data.mocap_pos, jnp.float32),
                    mocap_quat=jnp.asarray(env.data.mocap_quat, jnp.float32),
                )
                impl = forward(state.model, data)._impl
                n = int(np.asarray(impl.nacon).reshape(-1)[0])
                assert n <= int(impl.naconmax), "contact buffer overflowed"
                w = _by_pair(
                    np.asarray(impl.contact__geom)[:n],
                    np.asarray(impl.contact__dist)[:n],
                    np.asarray(impl.contact__frame)[:n, 0],
                )
                for pair in set(c) | set(w):
                    s = stats[pair]
                    in_c, in_w = pair in c, pair in w
                    s["c"] += in_c
                    s["warp"] += in_w
                    s["c_only"] += in_c and not in_w
                    s["warp_only"] += in_w and not in_c
                    if in_c:
                        s["points_c"].append(len(c[pair][0]))
                    if in_w:
                        s["points_warp"].append(len(w[pair][0]))
                    if in_c and in_w:
                        s["depth_gap"].append(abs(min(c[pair][0]) - min(w[pair][0])))
                        nc, nw = np.mean(c[pair][1], 0), np.mean(w[pair][1], 0)
                        cos = nc @ nw / (np.linalg.norm(nc) * np.linalg.norm(nw))
                        s["angle"].append(
                            float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
                        )
                states += 1
            obs, *_ = env.step(policy.get_action(obs))

    names = mujoco.mjtGeom
    rows = []
    for (g1, g2), s in sorted(stats.items()):
        types = sorted(
            names(int(c_model.geom_type[g])).name[7:].lower() for g in (g1, g2)
        )
        rows.append(
            {
                "task": task,
                "geoms": [_geom_label(c_model, g1), _geom_label(c_model, g2)],
                "types": types,
                "states": states,
                "touching_c": s["c"],
                "touching_warp": s["warp"],
                "c_only": s["c_only"],
                "warp_only": s["warp_only"],
                "points_c_mean": float(np.mean(s["points_c"]))
                if s["points_c"]
                else None,
                "points_warp_mean": float(np.mean(s["points_warp"]))
                if s["points_warp"]
                else None,
                "depth_gap_max": max(s["depth_gap"], default=None),
                "normal_angle_max_deg": max(s["angle"], default=None),
            }
        )
    return rows


def _line(task: str, row: dict) -> str:
    def fmt(value, spec: str) -> str:
        return "-" if value is None else format(value, spec)

    points = (
        f"{fmt(row['points_c_mean'], '.1f')} / {fmt(row['points_warp_mean'], '.1f')}"
    )
    return (
        f"{task:24s} {' / '.join(row['geoms']):44s} {'-'.join(row['types']):16s}"
        f" touch C {row['touching_c']:4d} Warp {row['touching_warp']:4d}"
        f" (only C {row['c_only']}, only Warp {row['warp_only']})"
        f"  points {points}"
        f"  depth gap {fmt(row['depth_gap_max'], '.1e')}"
        f"  normal {fmt(row['normal_angle_max_deg'], '.1f')} deg"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="append one JSON line per geom pair")
    arguments = parser.parse_args()
    provenance = {"commit": _commit(), **_environment()}
    for task in arguments.task:
        rows = audit(
            task, arguments.episodes, arguments.steps, arguments.every, arguments.seed
        )
        for row in rows:
            row.update(
                provenance,
                episodes=arguments.episodes,
                every=arguments.every,
                seed=arguments.seed,
            )
            print(_line(task, row), flush=True)
            if arguments.out:
                with open(arguments.out, "a") as handle:
                    handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

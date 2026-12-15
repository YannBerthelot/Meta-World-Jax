"""How far the gripper closes on a held cylinder, in C MuJoCo and on Warp.

Meta-World's push-v3 expert grasps the puck (a cylinder) between the box
pads and holds it; the gripper's opening (observation index 3) then shows how
deep the pads settle. This runs the expert in Meta-World's own simulation
under five settings, and on metaworld-mjx with and without the gripper's
margins, and reports the median reading over the steps after --held-from
(when the puck is held) and, in C MuJoCo, the mean number of contacts
between the pads and the puck:

- Meta-World as shipped;
- with this package's changes to the model (native CCD off, 6 solver and
  line-search iterations);
- the same, with the gripper's 1 mm margins zeroed, as this package had
  them before warp_margins;
- the same, with C MuJoCo's multi-point search for convex pairs off
  (``mjDSBL_MULTICCD``): one contact per pad, as unpatched MuJoCo Warp gives;
- Meta-World as shipped with only that search off.

    python tools/held_grip.py --episodes 8
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from checkout import committed
from same_policy import _environment

TASK = "push-v3"
SETTINGS = {
    "metaworld": (),
    # Named for what they hold: rows written before warp_margins call the
    # zeroed-margins arm "port_settings" (docs/data/held-grip.jsonl).
    "port_settings_margins_kept": ("port",),
    "port_settings_zeroed_margins": ("port", "zeroed_margins"),
    "port_settings_no_multiccd": ("port", "no_multiccd"),
    "metaworld_no_multiccd": ("no_multiccd",),
}


def c_side(settings, episodes: int, steps: int, held_from: int, seed: int):
    import metaworld.env_dict as env_dict
    import metaworld.policies as policies

    env = env_dict.ALL_V3_ENVIRONMENTS[TASK]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(seed)
    model = env.model
    if "port" in settings:
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        model.opt.iterations = 6
        model.opt.ls_iterations = 6
    if "zeroed_margins" in settings:
        model.geom_margin[:] = 0.0
    if "no_multiccd" in settings:
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
    geom = mujoco.mjtObj.mjOBJ_GEOM
    pad_names = ("leftpad_geom", "rightpad_geom")
    pads = {mujoco.mj_name2id(model, geom, n) for n in pad_names}
    puck = mujoco.mj_name2id(model, geom, "objGeom")
    assert -1 not in pads and puck != -1
    policy = policies.ENV_POLICY_MAP[TASK]()
    readings, contacts = [], []
    for _ in range(episodes):
        env._freeze_rand_vec = False
        env.reset()
        env._freeze_rand_vec = True
        obs, _ = env.reset()
        for t in range(steps):
            obs, *_ = env.step(policy.get_action(obs))
            if t >= held_from:
                readings.append(obs[3])
                pairs = ({c.geom1, c.geom2} for c in env.data.contact[: env.data.ncon])
                contacts.append(sum(1 for p in pairs if puck in p and p & pads))
    return float(np.median(readings)), float(np.mean(contacts))


def warp_side(
    episodes: int, steps: int, held_from: int, seed: int, zeroed_margins: bool
) -> float:
    import metaworld.policies as policies

    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    config = SawyerXYZConfig(
        partially_observable=False, zero_geom_margins=zeroed_margins
    )
    env = make(TASK, config=config)
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    policy = policies.ENV_POLICY_MAP[TASK]()
    state = reset(jax.random.split(jax.random.key(seed), episodes))
    readings = []
    for t in range(steps):
        obs = np.asarray(state.obs, dtype=np.float64)
        actions = np.stack([policy.get_action(o) for o in obs]).astype(np.float32)
        state = step(state, jnp.asarray(actions))
        if t >= held_from:
            readings.extend(np.asarray(state.obs)[:, 3].tolist())
    return float(np.median(readings))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--held-from", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="append one JSON line")
    arguments = parser.parse_args()
    run = (arguments.episodes, arguments.steps, arguments.held_from, arguments.seed)
    row = {
        "task": TASK,
        "commit": committed(),
        **_environment(),
        "episodes": arguments.episodes,
        "steps": arguments.steps,
        "held_from": arguments.held_from,
        "seed": arguments.seed,
    }
    for name, settings in SETTINGS.items():
        reading, contacts = c_side(settings, *run)
        row[name] = {"gripper_reading_median": reading, "pad_puck_contacts": contacts}
        print(f"C MuJoCo, {name:28s} reading {reading:.3f}  contacts {contacts:.1f}")
    for name, zeroed in (("warp", False), ("warp_zeroed_margins", True)):
        reading = warp_side(*run, zeroed_margins=zeroed)
        row[name] = {"gripper_reading_median": reading}
        print(f"MuJoCo Warp, {name:28s} reading {reading:.3f}")
    if arguments.out:
        with open(arguments.out, "a") as handle:
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

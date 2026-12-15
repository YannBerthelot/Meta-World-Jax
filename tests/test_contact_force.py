"""Meta-World's contact test, each stepped environment reading its own contacts.

Contract (Meta-World 3.0.0, ``SawyerXYZEnv.touching_object``,
sawyer_xyz_env.py:401-440): a pad pushes on an object when, summed over the
contacts between the pad's geom and the object's geom,
``efc_force[contact.efc_address]`` is positive; the gripper touches the object
when both pads do. stick-push-v3's success needs it
(sawyer_stick_push_v3.py:84-91).

Expected values are Meta-World's own: its scripted expert's states on
stick-push-v3, and for each, whether each pad's force on the stick is
positive. MuJoCo Warp keeps one contact buffer for every environment stepped
at once (vmapped), so the states run as one batch in which some environments
touch the stick and others do not. States are taken where the zeroed margins
of the port (docs/differences.md) cannot change the answer: every contact
between a pad and the stick penetrates (dist < 0), or there is none.
"""

import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx

from metaworld_mjx import make, mjx_env

FIELDS = ("qpos", "qvel", "mocap_pos", "mocap_quat", "qacc_warmstart")


def _metaworld_states(steps: int = 140):
    """Meta-World's expert on stick-push-v3 (frozen reset vector, seed 0, as
    tools/one_step.py): the state after each step, and whether each pad's
    contacts with the stick carry a positive force, and their depths."""
    import metaworld.env_dict as env_dict
    import metaworld.policies as policies

    env = env_dict.ALL_V3_ENVIRONMENTS["stick-push-v3"]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env._freeze_rand_vec = False
    env.seed(0)
    env.reset()
    env._freeze_rand_vec = True
    obs, _ = env.reset()
    policy = policies.ENV_POLICY_MAP["stick-push-v3"]()
    stick = env._get_id_main_object()
    pads = (env.data.geom("leftpad_geom").id, env.data.geom("rightpad_geom").id)
    states = []
    for _ in range(steps):
        obs, *_ = env.step(policy.get_action(obs))
        row = {f: getattr(env.data, f).copy() for f in FIELDS}
        for side, pad in zip(("left", "right"), pads, strict=True):
            contacts = [
                c for c in env.data.contact if {pad, stick} <= {c.geom1, c.geom2}
            ]
            row[side] = sum(env.data.efc_force[c.efc_address] for c in contacts) > 0
            row[side + "_depths"] = [c.dist for c in contacts]
        # The rule above is touching_object's, per pad: check it against it.
        assert env.touching_main_object == (row["left"] and row["right"])
        states.append(row)
    return states


def _clear_of_margins(row) -> bool:
    return all(d < 0 for side in ("left", "right") for d in row[side + "_depths"])


def test_each_environment_reads_its_own_pad_contacts():
    """Bugs caught: reading MuJoCo Warp's shared contact buffer as if it were
    the environment's own (an environment far from the stick then touches it
    because another one in the batch does), and counting a contact that is
    not between the two geoms (the left pad then pushes on the stick when
    only the right one does)."""
    states = _metaworld_states()
    usable = [r for r in states if _clear_of_margins(r)]
    both = [r for r in usable if r["left"] and r["right"]]
    one = [r for r in usable if r["left"] != r["right"]]
    neither = [r for r in usable if not r["left_depths"] and not r["right_depths"]]
    assert both and one and neither  # the expert's episode has all three
    batch = [both[0], neither[0], one[0], both[-1], neither[-1]]

    # Meta-World's state is copied whole (joints, mocap target, warm start),
    # so the port's reset is not needed: fresh data from the task's model.
    env = make("stick-push-v3")
    blank = mjx_env.make_data(env.mj_model, env.mjx_model)
    left, right, stick = (
        mjx_env.geom_id(env.mj_model, name)
        for name in ("leftpad_geom", "rightpad_geom", "objGeom")
    )

    def pad_forces(qpos, qvel, mocap_pos, mocap_quat, qacc_warmstart):
        data = blank.replace(
            qpos=qpos,
            qvel=qvel,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
            qacc_warmstart=qacc_warmstart,
        )
        data = mjx.forward(env.mjx_model, data)
        return (
            mjx_env.contact_force(data, left, stick),
            mjx_env.contact_force(data, right, stick),
        )

    columns = [
        jnp.asarray(np.stack([r[f] for r in batch]), jnp.float32) for f in FIELDS
    ]
    left_force, right_force = jax.jit(jax.vmap(pad_forces))(*columns)

    np.testing.assert_array_equal(
        np.asarray(left_force) > 0, [r["left"] for r in batch]
    )
    np.testing.assert_array_equal(
        np.asarray(right_force) > 0, [r["right"] for r in batch]
    )

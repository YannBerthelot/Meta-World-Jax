"""Core MJX environment primitives for metaworld_mjx."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from mujoco import mjx


@struct.dataclass
class State:
    """Environment state for training and inference."""

    model: mjx.Model
    data: mjx.Data
    obs: jax.Array
    reward: jax.Array
    truncated: jax.Array
    terminated: jax.Array
    metrics: dict[str, jax.Array] = struct.field(default_factory=dict)
    info: dict[str, Any] = struct.field(default_factory=dict)


def load_mj_model(
    xml_path: str,
    *,
    timestep: float | None = None,
    solver_iterations: int = 6,
    ls_iterations: int = 6,
    zero_geom_margins: bool = False,
    excluded_pairs: tuple[tuple[str, str], ...] = (),
) -> mujoco.MjModel:
    """Load a MuJoCo model with this package's settings: native CCD off and
    the solver's iterations. Meta-World's 1 mm gripper margins are kept unless
    zero_geom_margins. excluded_pairs: (body, geom) names whose bodies'
    contacts are excluded; a geom's unnamed body takes the geom's name."""
    if excluded_pairs:
        spec = mujoco.MjSpec.from_file(xml_path)
        for body_name, geom_name in excluded_pairs:
            body = spec.geom(geom_name).parent
            body.name = body.name or geom_name
            spec.add_exclude(bodyname1=body_name, bodyname2=body.name)
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(xml_path)
    if timestep is not None:
        model.opt.timestep = timestep
    model.opt.iterations = solver_iterations
    model.opt.ls_iterations = ls_iterations
    # MuJoCo Warp sends box-box pairs to its convex collider unless native CCD
    # is disabled, and that path gives every point of a contact patch the same
    # (deepest) depth; the primitive collider keeps per-point depths like
    # MuJoCo C. Warp ignores this flag otherwise.
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    # Meta-World's gripper boxes have a 1 mm margin, which MuJoCo Warp 4.1
    # takes as C does. Zeroed only on request.
    if zero_geom_margins:
        model.geom_margin[:] = 0.0
    return model


def make_data(
    mj_model: mujoco.MjModel,
    mjx_model: mjx.Model,
    *,
    qpos: jax.Array | None = None,
    qvel: jax.Array | None = None,
    ctrl: jax.Array | None = None,
    mocap_pos: jax.Array | None = None,
    mocap_quat: jax.Array | None = None,
    naconmax: int = 2000,
    njmax: int = 1000,
) -> mjx.Data:
    """Initialize MJX data from a MuJoCo model."""
    impl = mjx_model.impl.value
    data = mjx.make_data(
        mj_model,
        impl=impl,
        naconmax=naconmax,
        njmax=njmax,
    )
    if qpos is not None:
        data = data.replace(qpos=qpos)
    if qvel is not None:
        data = data.replace(qvel=qvel)
    if ctrl is not None:
        data = data.replace(ctrl=ctrl)
    if mocap_pos is not None:
        data = data.replace(mocap_pos=mocap_pos.reshape(mj_model.nmocap, -1))
    if mocap_quat is not None:
        data = data.replace(mocap_quat=mocap_quat.reshape(mj_model.nmocap, -1))
    return data


def step(
    model: mjx.Model,
    data: mjx.Data,
    ctrl: jax.Array,
    n_substeps: int = 1,
) -> mjx.Data:
    """Apply controls and step physics for ``n_substeps``.

    Raises, when the jitted program runs, if a substep ran out of MuJoCo
    Warp's room for contacts or constraint rows (see ``stop_if_overflowed``).
    """

    def single_step(carry, _):
        data, used = carry
        data = mjx.step(model, data.replace(ctrl=ctrl))
        # Warp's counters hold only the latest substep: keep the most any
        # substep used, and check once per step.
        return (data, room_used(data, used)), None

    data, used = jax.lax.scan(
        single_step, (data, room_used(data)), None, length=n_substeps
    )[0]
    stop_if_overflowed(data, used)
    return data


def room_used(
    data: mjx.Data, most: tuple[jax.Array, jax.Array] | None = None
) -> tuple[jax.Array, jax.Array]:
    """The contact slots and constraint rows data's last physics step used
    (the most since ``most``, if given). Under vmap the contact count is the
    whole batch's: MuJoCo Warp gives every world one shared buffer."""
    impl = data._impl  # MJX's MuJoCo Warp fields: counters and capacities
    used = (
        jnp.maximum(jnp.max(impl.nacon), jnp.max(impl.ncollision)),
        jnp.max(impl.nefc),
    )
    if most is None:
        return used
    return jnp.maximum(used[0], most[0]), jnp.maximum(used[1], most[1])


def stop_if_overflowed(data: mjx.Data, used: tuple[jax.Array, jax.Array]) -> None:
    """Raise, when the program runs, if a step needed more contact slots than
    the buffer all worlds share (``naconmax``) or a world more constraint rows
    than it has (``njmax``). MuJoCo Warp drops what does not fit and goes on
    with wrong physics. Works under vmap and jit."""
    impl = data._impl
    contacts, rows = used
    contact_room, row_room = jnp.min(impl.naconmax), jnp.min(impl.njmax)
    overflowed = (contacts > contact_room) | (rows > row_room)

    def report(pending: jax.Array) -> jax.Array:
        jax.debug.callback(_raise_overflow, contacts, contact_room, rows, row_room)
        return jnp.zeros_like(pending)

    # A host callback on every step would cost far more than the check: this
    # while_loop calls back only on a step that overflowed (as gymnasium-mjx).
    jax.lax.while_loop(lambda pending: pending, report, overflowed)


def _raise_overflow(contacts, contact_room, rows, row_room) -> None:
    if np.max(contacts) > np.min(contact_room):
        raise ValueError(
            f"MuJoCo Warp dropped contacts: a step needed {np.max(contacts)}"
            f" contact slots and the buffer all stepped environments share"
            f" holds {np.min(contact_room)}. Pass a larger naconmax in"
            " SawyerXYZConfig, or step fewer environments at once."
        )
    if np.max(rows) > np.min(row_room):
        raise ValueError(
            f"MuJoCo Warp dropped constraints: an environment needed"
            f" {np.max(rows)} constraint rows and has room for"
            f" {np.min(row_room)}. Pass a larger njmax in SawyerXYZConfig."
        )


_CONTACT_ROW_TYPES = tuple(
    int(t)
    for t in (
        mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS,
        mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL,
        mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC,
    )
)


def contact_force(data: mjx.Data, geom: int, other: int) -> jax.Array:
    """Sum, over the contacts between two geoms, of the force on each
    contact's first constraint row: Meta-World's
    ``efc_force[contact.efc_address]`` (``SawyerXYZEnv.touching_object``),
    the normal force under its elliptic cones.

    Under vmap MuJoCo Warp keeps one contact buffer for all the worlds, in
    which a world cannot tell its own contacts. Its constraint rows are its
    own, though, and each contact row names its contact in that buffer
    (``efc_id``), so the sum runs over the world's rows: a row counts when
    it is a contact's first (``contact.efc_address[efc_id, 0]`` is the row)
    and that contact is between the two geoms. Works under vmap and jit.
    """
    impl = data._impl  # MJX's MuJoCo Warp fields: contacts and constraint rows
    rows = jnp.arange(impl.efc__force.shape[-1])
    is_contact_row = (rows < impl.nefc) & jnp.isin(
        impl.efc__type, jnp.array(_CONTACT_ROW_TYPES)
    )
    contact = jnp.where(is_contact_row, impl.efc__id, 0)
    pair = impl.contact__geom[contact]
    between = jnp.any(pair == geom, axis=-1) & jnp.any(pair == other, axis=-1)
    first_row = impl.contact__efc_address[contact, 0] == rows
    counted = is_contact_row & first_row & between
    return jnp.sum(jnp.where(counted, impl.efc__force, 0.0), axis=-1)


def _quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_to_mat(q: jax.Array) -> jax.Array:
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack(
        [
            jnp.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                axis=-1,
            ),
            jnp.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                axis=-1,
            ),
            jnp.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                axis=-1,
            ),
        ],
        axis=-2,
    )


class StaticGeoms:
    """World poses of geoms on bodies welded to the world.

    MuJoCo Warp computes these poses once in ``make_data`` and skips them in
    kinematics, so after ``model.body_pos`` of a world-fixed body changes they
    keep the layout the data was created with and collisions happen there.
    ``refresh`` recomputes them from the model and writes them into ``data``.
    """

    def __init__(self, mj_model: mujoco.MjModel):
        static_body = (mj_model.body_weldid == 0) & (
            mj_model.body_mocapid[mj_model.body_rootid] == -1
        )
        # Body ids are topologically sorted, so parents are placed before children.
        self._body_ids = [int(b) for b in np.nonzero(static_body)[0] if b > 0]
        self._parent_ids = [int(mj_model.body_parentid[b]) for b in self._body_ids]
        self._geom_ids = np.nonzero(static_body[mj_model.geom_bodyid])[0]
        self._geom_body_ids = mj_model.geom_bodyid[self._geom_ids]
        self._nbody = mj_model.nbody

    def refresh(self, model: mjx.Model, data: mjx.Data) -> mjx.Data:
        if self._geom_ids.size == 0:
            return data
        # Full float32 products. At JAX's default precision a GPU multiplies
        # these in TF32 (10-bit mantissa) once resets are vmapped: that put
        # door-close-v3's safe 0.2 mm from where Meta-World has it, and the
        # open door, which starts 1 mm into the safe, was pushed up to 20%
        # harder or softer than in Meta-World.
        highest = jax.lax.Precision.HIGHEST
        pos = jnp.zeros((self._nbody, 3), dtype=data.geom_xpos.dtype)
        quat = jnp.zeros((self._nbody, 4), dtype=data.geom_xpos.dtype).at[:, 0].set(1.0)
        for body, parent in zip(self._body_ids, self._parent_ids):
            parent_mat = _quat_to_mat(quat[parent])
            offset = jnp.matmul(parent_mat, model.body_pos[body], precision=highest)
            pos = pos.at[body].set(pos[parent] + offset)
            quat = quat.at[body].set(_quat_mul(quat[parent], model.body_quat[body]))

        geoms = jnp.asarray(self._geom_ids)
        body_quat = quat[self._geom_body_ids]
        geom_xpos = pos[self._geom_body_ids] + jnp.einsum(
            "gij,gj->gi",
            _quat_to_mat(body_quat),
            model.geom_pos[geoms],
            precision=highest,
        )
        geom_xmat = _quat_to_mat(_quat_mul(body_quat, model.geom_quat[geoms]))
        return data.replace(
            geom_xpos=data.geom_xpos.at[geoms].set(geom_xpos),
            geom_xmat=data.geom_xmat.at[geoms].set(
                geom_xmat.reshape(data.geom_xmat[geoms].shape)
            ),
        )


def body_id(mj_model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)


def site_id(mj_model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, name)


def geom_id(mj_model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)


def joint_id(mj_model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)


def site_xpos(data: mjx.Data, site_ids: jax.Array) -> jax.Array:
    site_ids = jnp.asarray(site_ids)
    if site_ids.ndim == 0:
        return data.site_xpos[site_ids]
    return data.site_xpos[site_ids]


def body_xpos(data: mjx.Data, body_ids: jax.Array) -> jax.Array:
    body_ids = jnp.asarray(body_ids)
    if body_ids.ndim == 0:
        return data.xpos[body_ids]
    return data.xpos[body_ids]


def body_xquat(data: mjx.Data, body_ids: jax.Array) -> jax.Array:
    body_ids = jnp.asarray(body_ids)
    if body_ids.ndim == 0:
        return data.xquat[body_ids]
    return data.xquat[body_ids]


def geom_xpos(data: mjx.Data, geom_ids: jax.Array) -> jax.Array:
    geom_ids = jnp.asarray(geom_ids)
    if geom_ids.ndim == 0:
        return data.geom_xpos[geom_ids]
    return data.geom_xpos[geom_ids]


def geom_xquat(data: mjx.Data, geom_ids: jax.Array) -> jax.Array:
    """Quaternion from geom orientation matrix (w, x, y, z)."""
    xmat = data.geom_xmat[geom_ids].reshape(-1, 3, 3)
    w = (
        jnp.sqrt(
            jnp.maximum(1.0 + xmat[..., 0, 0] + xmat[..., 1, 1] + xmat[..., 2, 2], 0.0)
        )
        / 2.0
    )
    x = (
        jnp.sign(xmat[..., 2, 1] - xmat[..., 1, 2])
        * jnp.sqrt(
            jnp.maximum(1.0 + xmat[..., 0, 0] - xmat[..., 1, 1] - xmat[..., 2, 2], 0.0)
        )
        / 2.0
    )
    y = (
        jnp.sign(xmat[..., 0, 2] - xmat[..., 2, 0])
        * jnp.sqrt(
            jnp.maximum(1.0 - xmat[..., 0, 0] + xmat[..., 1, 1] - xmat[..., 2, 2], 0.0)
        )
        / 2.0
    )
    z = (
        jnp.sign(xmat[..., 1, 0] - xmat[..., 0, 1])
        * jnp.sqrt(
            jnp.maximum(1.0 - xmat[..., 0, 0] - xmat[..., 1, 1] + xmat[..., 2, 2], 0.0)
        )
        / 2.0
    )
    return jnp.stack([w, x, y, z], axis=-1)

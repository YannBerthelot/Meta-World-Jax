"""Faces at zero clearance or 1 micrometre apart: no contact C lacks (warp_flush.py).

warp_flush gives MuJoCo Warp the contacts of curved geoms that overlap C's
way by micrometres (tests/test_warp_multiccd.py, shallow). It must not add
contacts where faces only touch or stand apart:

- stick-push-v3's thermos: a cylinder (radius 0.062) whose cap rests on the
  table at exactly zero clearance. C MuJoCo 4.1 (float64) finds no contact;
  a rule that kept pairs within float32's rounding of zero gave Warp one,
  and moved the reset's hand by 1.1 mm.
- the button-press tasks' button: a cylinder (radius 0.026) between two
  housing boxes 0.052 apart, moved 1 micrometre off them, and a cylinder's
  side 1 micrometre from a box's edge: neither simulator touches.

At exactly zero clearance C is not consistent: the button between its
housing (no gap) gets one contact a box at depth 0 in C 4.1 and none in Warp,
with or without warp_flush. That difference is left (docs/differences.md).
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from metaworld_mjx.warp_patches import apply_warp_patches

# buttonbox.xml's boxes 41 and 42 and the button's geom 46, at button-press-v3's
# reset place; the button slides along -y on its joint.
XML = """<mujoco><worldbody><body pos="-0.09669447 0.89066351 0.115">
  <geom name="left" type="box" pos="{left} 0.012 0" size="0.047 0.102 0.024"/>
  <geom name="right" type="box" pos="{right} 0.012 0" size="0.047 0.102 0.024"/>
  <body><joint type="slide" axis="0 -1 0"/>
    <geom name="button" type="cylinder" euler="1.57 0 0" pos="0 -0.166 0"
          size="0.026 0.008"/></body>
</body></worldbody></mujoco>"""
#: Applied at collection, before any test builds a convex kernel: the flush
#: patch rebuilds the CCD kernel builder, which a built kernel would pin.
PATCHES = apply_warp_patches()
#: Button positions with the cylinder between the boxes (y overlap).
PRESSES = np.linspace(-0.077, -0.085, 9)


def contacts(apart: float):
    """Per press and side ("left", "right"): C's and Warp's (depths, points)."""
    model = mujoco.MjModel.from_xml_string(
        XML.format(left=-0.073 - apart, right=0.073 + apart)
    )
    button = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "button")
    sides = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in ("left", "right")
    }
    data = mujoco.MjData(model)
    c_side = []
    for press in PRESSES:
        data.qpos[0] = press
        mujoco.mj_forward(model, data)
        found = data.contact[: data.ncon]
        c_side.append(
            {
                name: (
                    np.array(
                        [k.dist for k in found if {k.geom1, k.geom2} == {button, g}]
                    ),
                    np.array(
                        [k.pos for k in found if {k.geom1, k.geom2} == {button, g}]
                    ),
                )
                for name, g in sides.items()
            }
        )

    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=16 * len(PRESSES))
    batch = jax.vmap(lambda q: warp_data.replace(qpos=q))(
        jnp.asarray(PRESSES[:, None], jnp.float32)
    )
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(warp_model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    world = np.asarray(impl.contact__worldid)[:n]
    geoms = np.asarray(impl.contact__geom)[:n]
    dist = np.asarray(impl.contact__dist)[:n]
    pos = np.asarray(impl.contact__pos)[:n]
    warp_side = []
    for i in range(len(PRESSES)):
        warp_side.append({})
        for name, g in sides.items():
            mine = (world == i) & np.any(geoms == g, axis=1)
            warp_side[i][name] = (dist[mine], pos[mine])
    return c_side, warp_side


#: stick-push-v3's table (tablelink's box) and thermos cylinder, its cap on
#: the table top (z = 0) at Meta-World's sizes, at a few places on the table.
THERMOS_XML = """<mujoco><worldbody>
  <body pos="0 0.6 0"><geom name="table" type="box" pos="0 0 -0.46" size="0.7 0.4 0.46"/></body>
  <body><freejoint/><geom name="thermos" type="cylinder" size="0.062 0.02"/></body>
</worldbody></mujoco>"""
THERMOS_PLACES = [(x, y) for x in (0.0, 0.1, 0.2, 0.3) for y in (0.55, 0.6, 0.7)]


def test_cylinder_cap_flush_on_a_table_gets_no_contact_c_lacks():
    """Catches a rule that keeps pairs within float32's rounding of zero
    clearance: Warp then touched the thermos to the table, where C does not,
    and stick-push-v3's reset hand moved 1.1 mm from Meta-World's."""
    assert PATCHES["flush"]
    model = mujoco.MjModel.from_xml_string(THERMOS_XML)
    qpos = np.array([[x, y, 0.02, 1, 0, 0, 0] for x, y in THERMOS_PLACES])
    data = mujoco.MjData(model)
    c_count = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        c_count.append(data.ncon)
    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=16 * len(qpos))
    batch = jax.vmap(lambda q: warp_data.replace(qpos=q))(
        jnp.asarray(qpos, jnp.float32)
    )
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(warp_model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    np.testing.assert_array_equal(c_count, 0)
    assert n == 0


def test_button_a_micrometre_from_its_housing_does_not_touch():
    """Catches a flush rule wider than float32's rounding (5e-7 m here):
    it would invent contacts between faces C finds apart."""
    assert PATCHES["flush"]
    c_side, warp_side = contacts(apart=1e-6)
    for c, warp in zip(c_side, warp_side, strict=True):
        for name in ("left", "right"):
            assert len(c[name][0]) == 0 and len(warp[name][0]) == 0, name


#: A cylinder's side (radius 0.026, axis along z) a gap away from a box's
#: vertical edge, from directions around it; the box's local bounds of the
#: cylinder overlap the box, so Warp's midphase passes the pair to the
#: narrowphase, where the flush rule decides.
EDGE_XML = """<mujoco><worldbody>
  <body pos="-0.1 0.9 0.115"><geom name="box" type="box" size="0.047 0.102 0.024"/></body>
  <body><freejoint/><geom name="side" type="cylinder" size="0.026 0.008"/></body>
</worldbody></mujoco>"""
EDGE_ANGLES = np.radians([20.0, 35.0, 45.0, 55.0, 70.0])


def edge_contacts(gap: float) -> tuple[np.ndarray, np.ndarray]:
    """C's and Warp's contact counts for the cylinder gap from the box's
    (+x, +y) vertical edge, at each of EDGE_ANGLES."""
    model = mujoco.MjModel.from_xml_string(EDGE_XML)
    edge = np.array([-0.1 + 0.047, 0.9 + 0.102, 0.115])
    qpos = np.array(
        [
            np.r_[
                edge + (0.026 + gap) * np.array([np.cos(a), np.sin(a), 0.0]), 1, 0, 0, 0
            ]
            for a in EDGE_ANGLES
        ]
    )
    data = mujoco.MjData(model)
    c_count = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        c_count.append(data.ncon)
    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=16 * len(qpos))
    batch = jax.vmap(lambda q: warp_data.replace(qpos=q))(
        jnp.asarray(qpos, jnp.float32)
    )
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(warp_model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    world = np.asarray(impl.contact__worldid)[:n]
    return np.array(c_count), np.bincount(world, minlength=len(qpos))


def test_curved_side_a_micrometre_from_an_edge_does_not_touch():
    """Catches a flush rule wider than float32's rounding at these
    coordinates (4 ulp of 1 m: 4.8e-7 m): with 40 ulp, Warp finds contacts
    1 micrometre from the edge, where C finds none."""
    assert PATCHES["flush"]
    c_count, warp_count = edge_contacts(gap=1e-6)
    np.testing.assert_array_equal(c_count, 0)
    np.testing.assert_array_equal(warp_count, 0)

"""A mocap weld's reference acceleration on MuJoCo Warp, against C.

Contract (C MuJoCo 4.1, the oracle: mj_referenceConstraint and mj_Jdotv,
engine_core_constraint.c): at every state a weld's six rows have
efc_aref = -B vel - K I (pos - margin) - Jdot v, with Jdot v from that
state's own body velocities. MuJoCo Warp, stepping, must give C's rows at
each substep's state, to float32: 2e-5 relative (float32's 1.2e-7 over the
products of quaternions and Jacobians the rows sum; the model gives Warp
float32 numbers and C float64 ones). The model is Meta-World's weld (a mocap
body welded to a hand, torque scale 5, relpose -1 0 0 0) on a turning arm.

MuJoCo Warp 3.10 departed from C twice here, put right by this package's
warp_weld patch until Warp did it upstream: it ran com_vel after
make_constraint (Warp 4.1 runs it first: forward.needs_eq_com_vel) and
negated the hand quaternion's derivative where C conjugates it (fixed in
Warp 3.12). These tests now hold Warp 4.1 itself to C 4.1.
"""

import mujoco
import numpy as np
import pytest
from mujoco.mjx.third_party.mujoco_warp._src import forward, io

XML = """
<mujoco>
  <option timestep="0.0025"/>
  <worldbody>
    <body name="mocap" mocap="true" pos="0.25 0.05 0.55" quat="0.9 0.1 0.3 0.2"/>
    <body name="arm" pos="0 0 0.5">
      <joint type="hinge" axis="0 0 1" damping="1"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="1"/>
      <body name="hand" pos="0.2 0 0" quat="0 1 0 0">
        <joint type="hinge" axis="0 1 0" damping="1"/>
        <joint type="hinge" axis="1 0 0" damping="1"/>
        <geom type="box" size="0.03 0.02 0.01" mass="0.5"/>
      </body>
    </body>
  </worldbody>
  <equality><weld body1="mocap" body2="hand" solref="0.02 1"/></equality>
</mujoco>
"""
SUBSTEPS = 5  # Meta-World's frame skip
RTOL, ATOL = 2e-5, 1e-6


@pytest.fixture(scope="module")
def rows():
    """(C's aref, Warp's aref) for the weld's rows at each substep's state:
    Warp steps from C's forward, and C runs mj_forward at Warp's states."""
    model = mujoco.MjModel.from_xml_string(XML)
    # Meta-World's reset_mocap_welds: no anchors, relpose -1 0 0 0, torque scale 5.
    model.eq_data[0, :11] = np.array([0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 5.0])
    c = mujoco.MjData(model)
    c.qvel[:] = [3.0, -2.0, 4.0]  # the hand turns about all three axes
    mujoco.mj_forward(model, c)
    warp_model = io.put_model(model)
    warp = io.put_data(model, c, naconmax=16, njmax=32)
    out, seen = [], mujoco.MjData(model)
    for _ in range(SUBSTEPS):
        io.get_data_into(seen, model, warp)
        c.qpos[:], c.qvel[:] = seen.qpos, seen.qvel
        mujoco.mj_forward(model, c)
        forward.step(warp_model, warp)  # its forward is at the state seen
        io.get_data_into(seen, model, warp)
        assert c.nefc == seen.nefc == 6
        out.append((c.efc_aref.copy(), seen.efc_aref.copy()))
    return out


def test_weld_rotational_rows_take_cs_derivative_of_the_hands_quaternion(rows):
    """Catches Warp's negation of all four components of the hand
    quaternion's derivative where C conjugates it: at the first substep,
    whose velocities are current on both sides, the rotational rows were off
    by 3e-3 of their size (38 in 12,552)."""
    c, warp = rows[0]
    np.testing.assert_allclose(warp, c, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("substep", range(1, SUBSTEPS))
def test_weld_rows_use_the_substeps_own_velocities(rows, substep):
    """Catches Jdot v from the previous substep's velocities (Warp's
    make_constraint runs before its com_vel): from the second substep on,
    with the sign above fixed, all six rows were off, by up to 7.0 on the
    rotational rows (of 12,600) and 0.65 on the translational ones (of
    135)."""
    c, warp = rows[substep]
    np.testing.assert_allclose(warp, c, rtol=RTOL, atol=ATOL)

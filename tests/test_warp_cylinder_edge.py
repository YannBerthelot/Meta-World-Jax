"""A box face on a cylinder's side near its rim gets C MuJoCo's contacts.

Contract (C MuJoCo 4.1, mjc_multicontact): an edge-face contact on a
cylinder clips the side line at the azimuth of the face's normal
(cylinderEdge). The poses are coffee-push-v3's grasp (episode 9 of seed 0,
step 75): the mug, tilted 3.6 degrees, and a gripper pad whose broad face
presses 5 mm into the mug's side, its lower end about 1 cm below the cap's
rim. C keeps one contact, at the rim, for the pad shifted up or down by a
few millimetres. Unpatched, MuJoCo Warp 4.1 built the line through its
float32 support vertex, 1 mm round the side, and kept a second point on the
side (the grasp then held where C's slips). Counts are exact and the point
within 1 mm, as in tests/test_warp_multiccd.py.
"""

import jax
import mujoco
import numpy as np
import pytest
from mujoco import mjx

from metaworld_mjx.warp_patches import apply_warp_patches

#: Applied at collection, before any test builds a convex kernel.
PATCHES = apply_warp_patches()

MUG_POS = [0.0226633, 0.7151927, 0.0661273]
MUG_QUAT = [0.9977539, 0.0172028, 0.0268082, -0.0589281]
PAD_POS = [0.0400063, 0.739712, 0.1006173]
PAD_QUAT = [0.7013919, 0.0122295, 0.7125196, 0.0146828]


def scene(shift: float) -> str:
    f = lambda v: " ".join(f"{x:.9g}" for x in v)
    pad = np.asarray(PAD_POS) + [0.0, 0.0, shift]
    return f"""<mujoco><worldbody>
  <body pos="{f(MUG_POS)}" quat="{f(MUG_QUAT)}"><geom type="cylinder" size="0.028 0.033"/></body>
  <body pos="{f(pad)}" quat="{f(PAD_QUAT)}"><freejoint/><geom type="box" size="0.045 0.003 0.015"/></body>
</worldbody></mujoco>"""


@pytest.mark.parametrize("shift", [-0.003, 0.0, 0.003, 0.006])
def test_pad_on_mug_rim_gets_c_mujocos_single_contact(shift):
    """Catches Warp's cylinder side line built from its support vertex (two
    contacts a pad on coffee-push's mug, where C has one)."""
    assert PATCHES["cylinder_edge"]
    model = mujoco.MjModel.from_xml_string(scene(shift))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    c_points = np.array([c.pos for c in data.contact[: data.ncon]])
    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=16)
    impl = jax.jit(lambda d: mjx.forward(warp_model, d))(warp_data)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    warp_points = np.asarray(impl.contact__pos)[:n]
    assert len(c_points) == 1
    assert n == len(c_points)
    np.testing.assert_allclose(warp_points, c_points, atol=1e-3)

"""A mesh's edge on a box gets C MuJoCo's two contact points (warp_clip.py).

A block mesh (6 x 4 x 3 cm) turned 45 degrees about its long axis rests an
edge 0.1 to 2 mm deep in a box's top face, 4 cm across, so that the face
clips both ends of the edge, at y = 0.7 m and in a few headings. C MuJoCo clips the edge against the face and keeps its
two ends; MuJoCo Warp, before warp_clip, walked the edge as a closed polygon
and kept each end twice: four contacts, two pairs of coincident ones, as the
hand's mesh on door-unlock-v3's lock (docs/differences.md).

Tolerances: the count exactly; points within 1e-5 m of C's (closed-form
clipping of an edge in float32 at coordinates under 1 m); depths within
1e-6 m (EPA's tolerance, opt.ccd_tolerance).
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from metaworld_mjx.warp_patches import apply_warp_patches

#: Applied at collection, before any test builds a convex kernel.
PATCHES = apply_warp_patches()
BLOCK = " ".join(
    f"{x} {y} {z}"
    for x in (-0.03, 0.03)
    for y in (-0.02, 0.02)
    for z in (-0.015, 0.015)
)
XML = f"""<mujoco><asset><mesh name="block" vertex="{BLOCK}"/></asset><worldbody>
  <geom name="lock" type="box" pos="0 0.7 0" size="0.02 0.2 0.05"/>
  <body><freejoint/><geom name="block" type="mesh" mesh="block"/></body>
</worldbody></mujoco>"""
HEADINGS = np.radians([0.0, 17.0, 40.0])
DEPTHS = (1e-4, 5e-4, 2e-3)


def poses() -> np.ndarray:
    """qpos: the block's edge along x, down, depth deep in the box's top."""
    rows = []
    # Turned 45 deg about x, the block's lowest edge (y = -0.02, z = -0.015)
    # is (0.02 + 0.015) / sqrt(2) below its centre.
    reach = (0.02 + 0.015) / np.sqrt(2)
    for heading in HEADINGS:
        for depth in DEPTHS:
            roll, yaw = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(roll, np.array([1.0, 0, 0]), np.pi / 4)
            mujoco.mju_axisAngle2Quat(yaw, np.array([0, 0, 1.0]), heading)
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, yaw, roll)
            rows.append(np.r_[0.0, 0.7, 0.05 + reach - depth, quat])
    return np.array(rows)


def test_mesh_edge_on_a_box_gets_c_mujocos_two_points():
    """Catches an edge clipped as a closed polygon kept whole: Warp then has
    four contacts (each end twice) where C has two."""
    assert PATCHES["edge_clip"]
    model = mujoco.MjModel.from_xml_string(XML)
    qpos = poses()
    data = mujoco.MjData(model)
    c_points, c_depth = [], []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        c_points.append(np.array([c.pos for c in data.contact[: data.ncon]]))
        c_depth.append(min((c.dist for c in data.contact[: data.ncon]), default=np.nan))
    assert all(len(p) == 2 for p in c_points)  # C finds the edge's two ends

    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=8 * len(qpos))
    batch = jax.vmap(lambda q: warp_data.replace(qpos=q))(
        jnp.asarray(qpos, jnp.float32)
    )
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(warp_model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    world = np.asarray(impl.contact__worldid)[:n]
    pos = np.asarray(impl.contact__pos)[:n]
    dist = np.asarray(impl.contact__dist)[:n]
    for i, (c, depth) in enumerate(zip(c_points, c_depth, strict=True)):
        mine = world == i
        assert mine.sum() == 2, f"pose {i}: {mine.sum()} points"
        nearest = np.linalg.norm(c[:, None] - pos[mine][None], axis=-1).min(1)
        np.testing.assert_array_less(nearest, 1e-5)
        assert abs(dist[mine].min() - depth) <= 1e-6

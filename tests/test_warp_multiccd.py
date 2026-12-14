"""MuJoCo Warp gives C MuJoCo's contacts for a cylinder on a box.

C MuJoCo 3.10 finds up to five contact points for a box on a cylinder (one,
then four perturbed searches, warp_multiccd.py); unpatched MuJoCo Warp finds
one. A puck-sized cylinder (radius and half-height 2 cm, as Meta-World's
objGeom) is set on a box in random poses, a third each of any orientation,
nearly cap-down and nearly side-down, and both simulators detect its
contacts: at depths of 0.2 to 2 mm, and at 1 to 50 micrometres, where
MuJoCo Warp's GJK and the start of its EPA missed overlaps that C finds
(warp_gjk.py). Both patches are on, as SawyerXYZEnv applies them, and before
either test builds a kernel.

Tolerances: the counts are compared per pose, and float32 against float64
puts a new point on either side of C's distinctness threshold (1e-3 of the
smaller bounding radius) now and then, so 95% of poses must agree, not all.
Positions are compared at 1 mm, 5% of the radius: on a flat face GJK and EPA
may return any point of the face, in float32 not always C's.
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from metaworld_mjx.warp_gjk import patch_warp_gjk_intersect
from metaworld_mjx.warp_multiccd import patch_warp_convex_search

RADIUS = HALF_HEIGHT = 0.02
XML = f"""<mujoco><worldbody>
  <geom type="box" size="0.1 0.1 0.02" pos="0 0 -0.02"/>
  <body><freejoint/><geom type="cylinder" size="{RADIUS} {HALF_HEIGHT}"/></body>
</worldbody></mujoco>"""
POSES = 150


def lowest_point(axis: np.ndarray) -> np.ndarray:
    """The cylinder's lowest point, from its centre, for a unit axis."""
    down = np.array([0.0, 0.0, -1.0])
    radial = down - (down @ axis) * axis
    norm = np.linalg.norm(radial)
    rim = RADIUS * radial / norm if norm > 1e-12 else 0.0
    return np.sign(down @ axis) * HALF_HEIGHT * axis + rim


def random_poses(rng: np.random.Generator, depths: tuple[float, float]) -> np.ndarray:
    cap_down = np.array([1.0, 0.0, 0.0, 0.0])
    side_down = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
    poses = []
    for i in range(POSES):
        if i % 3 == 0:
            quat = rng.normal(size=4)
        else:
            quat = (cap_down if i % 3 == 1 else side_down) + np.r_[
                0, rng.normal(scale=0.02, size=3)
            ]
        quat /= np.linalg.norm(quat)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        lowest = lowest_point(mat.reshape(3, 3)[:, 2])
        height = -lowest[2] - rng.uniform(*depths)
        poses.append(np.r_[rng.uniform(-0.05, 0.05, size=2), height, quat])
    return np.array(poses)


def contact_points(poses: np.ndarray) -> tuple[list, list]:
    """Each pose's contact positions, in C MuJoCo and in MuJoCo Warp."""
    assert patch_warp_convex_search() and patch_warp_gjk_intersect()
    model = mujoco.MjModel.from_xml_string(XML)

    data = mujoco.MjData(model)
    c_points = []
    for qpos in poses:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        c_points.append(np.array([c.pos for c in data.contact[: data.ncon]]))

    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=8 * POSES)
    batch = jax.vmap(lambda q: warp_data.replace(qpos=q))(
        jnp.asarray(poses, jnp.float32)
    )
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(warp_model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    world = np.asarray(impl.contact__worldid)[:n]
    positions = np.asarray(impl.contact__pos)[:n]
    return c_points, [positions[world == i] for i in range(POSES)]


def test_cylinder_on_box_gets_c_mujocos_contact_points():
    """Catches the search being off (one point a pose, against C's 3-5) or
    finding other points than C's."""
    c_points, warp_points = contact_points(
        random_poses(np.random.default_rng(0), depths=(2e-4, 2e-3))
    )

    c_counts = np.array([len(p) for p in c_points])
    warp_counts = np.array([len(p) for p in warp_points])
    assert c_counts.mean() > 3  # the poses do exercise the search
    assert np.mean(c_counts == warp_counts) >= 0.95
    near = [
        np.min(np.linalg.norm(c - w, axis=1)) <= 1e-3
        for c, ws in zip(c_points, warp_points, strict=True)
        for w in ws
    ]
    assert np.mean(near) >= 0.95


def test_shallow_cylinder_on_box_touches_as_in_c_mujoco():
    """Catches MuJoCo Warp's GJK without C's intersection fallback, or its
    EPA giving up on the tetrahedron (warp_gjk.py off): unpatched, a cylinder
    resting 1 to 50 micrometres deep in a box gets no contact in a quarter of
    these poses (37 of 150) and a point count other than C's in a third.

    Touching must agree in 98% of poses: the shallowest is 1 micrometre deep,
    300 times float32's resolution on centimetre geoms (3e-9 m), so rounding
    alone should not flip one; 2% leaves room for float32 reductions that
    differ between platforms. Counts and positions as in the test above."""
    c_points, warp_points = contact_points(
        random_poses(np.random.default_rng(1), depths=(1e-6, 5e-5))
    )

    c_counts = np.array([len(p) for p in c_points])
    warp_counts = np.array([len(p) for p in warp_points])
    assert c_counts.min() > 0  # C finds every overlap
    assert np.mean((warp_counts > 0) == (c_counts > 0)) >= 0.98
    assert np.mean(c_counts == warp_counts) >= 0.95
    near = [
        np.min(np.linalg.norm(c - w, axis=1)) <= 1e-3
        for c, ws in zip(c_points, warp_points, strict=True)
        for w in ws
    ]
    assert np.mean(near) >= 0.95

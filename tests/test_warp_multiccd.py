"""MuJoCo Warp gives C MuJoCo's contacts for a cylinder on a box.

C MuJoCo 4.1 clips a cylinder's face (a 16-gon) or side (an edge) against a
box face in one pass, up to four points (engine_collision_convex.c,
maxContacts: faces 4, edges 2), and so does MuJoCo Warp 4.1. (C 3.10 found one
point and searched four perturbed poses for more, which this package's
warp_multiccd patch gave Warp 3.10; C 4.1 runs that search only for pairs it
cannot clip, none of them in Meta-World with native CCD on.) A puck-sized cylinder (radius and half-height 2 cm, as Meta-World's
objGeom) is set on a box in random poses, a third each of any orientation,
nearly cap-down and nearly side-down, and both simulators detect its
contacts: at depths of 0.2 to 2 mm, and at 1 to 50 micrometres, where
float32 GJK misses overlaps that C finds unless warp_flush searches again.
The package's patches are applied, as SawyerXYZEnv applies them, before any
test builds a kernel.

Tolerances: the counts are compared per pose, 95% of poses must agree, not
all, as float32 against float64 can flip a clipping test. Positions are
compared at 1 mm, 5% of the radius, for 90% of points: with the cap down
all 16 vertices of the cap's polygon lie within the box face, nearly equally
deep, and the reduction to four points breaks that tie by rounding; on 4.1
every point off C's (23 of 320 at 0.2-2 mm) is one vertex step (7.8 mm) round
the rim, in cap-down poses.
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from metaworld_mjx.warp_patches import apply_warp_patches

#: Applied at collection, before any test builds a convex kernel.
PATCHES = apply_warp_patches()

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
    """Catches the cylinder's face or side not clipped (one point a pose,
    where C finds 2 or 4) or points other than C's."""
    c_points, warp_points = contact_points(
        random_poses(np.random.default_rng(0), depths=(2e-4, 2e-3))
    )

    c_counts = np.array([len(p) for p in c_points])
    warp_counts = np.array([len(p) for p in warp_points])
    assert c_counts.max() == 4 and c_counts.mean() > 2  # multi-point poses
    assert np.mean(c_counts == warp_counts) >= 0.95
    near = [
        np.min(np.linalg.norm(c - w, axis=1)) <= 1e-3
        for c, ws in zip(c_points, warp_points, strict=True)
        for w in ws
    ]
    assert np.mean(near) >= 0.9


def test_shallow_cylinder_on_box_touches_as_in_c_mujoco():
    """Catches float32 GJK stalling short of shallow overlaps: on MuJoCo 3.10,
    unpatched, a cylinder resting 1 to 50 micrometres deep in a box got no
    contact in a quarter of these poses (37 of 150); on 4.1, without
    warp_flush, in 9 of 150 (all 1 to 8 micrometres deep).

    Touching must agree in 98% of poses: the shallowest is 1 micrometre deep,
    300 times float32's resolution on centimetre geoms (3e-9 m), so rounding
    alone should not flip one; 2% leaves room for float32 reductions that
    differ between platforms. Counts and positions as in the test above."""
    assert PATCHES["flush"]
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

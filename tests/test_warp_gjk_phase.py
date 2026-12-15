"""A capsule deep in a cylinder touches it, as in C MuJoCo.

MuJoCo Warp 3.10's gjk_phase shrinks a capsule to its axis for a first GJK
pass and, when that axis itself touches the other geom, restores both geoms'
sizes from values set only for spheres and capsules, so a cylinder loses its
radius and GJK finds no contact (warp_gjk.py backports MuJoCo 3.13's fix). A
capsule (radius 2 cm) is placed with its axis 0.05 to 5 mm inside a cylinder,
in random orientations, and both simulators detect the pair.

Tolerances: touching must agree in every pose (the overlap is at least 2 cm,
nowhere near float32's resolution); the point count in 95% of poses (C's
multi-point search lands a point on either side of its distinctness test now
and then in float32); the deepest point's depth to 1e-5 m (EPA's tolerance is
1e-6 of a 2 cm overlap, float32 rounding 1e-9).
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from metaworld_mjx.warp_gjk import patch_warp_gjk_intersect
from metaworld_mjx.warp_multiccd import patch_warp_convex_search

RADIUS, HALF_LENGTH = 0.02, 0.04
CYLINDER = (0.05, 0.05)  # radius, half-height; axis z, at the origin
XML = f"""<mujoco><worldbody>
  <geom type="cylinder" size="{CYLINDER[0]} {CYLINDER[1]}"/>
  <body><freejoint/><geom type="capsule" size="{RADIUS} {HALF_LENGTH}"/></body>
</worldbody></mujoco>"""
POSES = 150


def deep_poses(rng: np.random.Generator) -> np.ndarray:
    """The capsule's axis 0.05-5 mm below the cylinder's top, over its cap."""
    poses = []
    for _ in range(POSES):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        lowest_on_axis = -abs(mat.reshape(3, 3)[2, 2]) * HALF_LENGTH
        height = CYLINDER[1] - lowest_on_axis - rng.uniform(5e-5, 5e-3)
        poses.append(np.r_[rng.uniform(-0.03, 0.03, size=2), height, quat])
    return np.array(poses)


def test_capsule_with_its_axis_inside_a_cylinder_touches_it():
    """Catches the cylinder's radius zeroed in gjk_phase's deep path: Warp
    then finds no contact in about half of these poses."""
    assert patch_warp_convex_search() and patch_warp_gjk_intersect()
    model = mujoco.MjModel.from_xml_string(XML)
    poses = deep_poses(np.random.default_rng(0))

    data = mujoco.MjData(model)
    c_count, c_depth = [], []
    for qpos in poses:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        c_count.append(data.ncon)
        c_depth.append(min((c.dist for c in data.contact[: data.ncon]), default=np.nan))

    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=16 * POSES)
    batch = jax.vmap(lambda q: warp_data.replace(qpos=q))(
        jnp.asarray(poses, jnp.float32)
    )
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(warp_model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    world = np.asarray(impl.contact__worldid)[:n]
    dist = np.asarray(impl.contact__dist)[:n]
    w_count = np.bincount(world, minlength=POSES)
    w_depth = np.array(
        [dist[world == i].min() if w_count[i] else np.nan for i in range(POSES)]
    )

    c_count = np.array(c_count)
    assert (c_count > 0).mean() > 0.9  # the poses do overlap
    np.testing.assert_array_equal(w_count > 0, c_count > 0)
    assert np.mean(w_count == c_count) >= 0.95
    touching = c_count > 0
    np.testing.assert_allclose(
        w_depth[touching], np.array(c_depth)[touching], atol=1e-5
    )

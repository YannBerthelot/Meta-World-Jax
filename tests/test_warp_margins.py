"""MuJoCo Warp gives C MuJoCo's contacts for Meta-World's 1 mm gripper margins.

Meta-World's pads and claws are boxes (0.045 x 0.003 x 0.015) with a 1 mm
margin: C MuJoCo 4.1 reports a contact once a pad is within 1 mm of an
object, at the true signed distance. The objects the gripper touches are
boxes, capsules, spheres, cylinders and meshes (the dial's handle, the
hammer's handle, the basketball, the puck, box-close's handle mesh, at their
Meta-World sizes), and a flat-faced mesh. A pad is set near each in random
poses, half of them face-on, at a distance C measures (its contacts'
depth): within the margin, just outside it (a pose within it moved out
along the contact normal), and 0.1 to 1 mm deep. C MuJoCo, native CCD on
as Meta-World ships, and MuJoCo Warp 4.1, with this package's settings
(native CCD off), detect the contacts; C's are the expected values. Warp 3.10's
put_model refused these margins, which this package's warp_margins patch let
through; Warp 4.1 takes them upstream, so these tests hold Warp 4.1 itself.

Tolerances, from float32 against float64 and the solvers' stopping rules:
depths at 3e-6 m, as C's and Warp's EPA each stop within opt.ccd_tolerance
(1e-6) of the depth and float32 adds about 1e-7 at these coordinates (under
0.7 m); the primitive colliders' points at 1e-5 m (closed forms, a few dozen
float32 operations). For the pairs C searches (warp_multiccd.py), counts
agree in 90% of poses and points lie within 1 mm (on a flat face GJK and
EPA may return any point of it) for 95%: a perturbed point counts if
farther than 1e-3 of the smaller bounding radius (28 micrometres for the
puck) from those found, and the face-on poses, tilted by up to twice C's
1e-3 rad perturbation, put many points about that far apart, where EPA's
stopping point (and float32) decides either way; without margins
test_warp_multiccd.py holds 95% of its poses.
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from mujoco import mjx

from metaworld_mjx.asset_paths import asset_path

PAD = 'type="box" size="0.045 0.003 0.015" margin="0.001"'
MARGIN = 1e-3
#: Each object at its own place, far enough from the others for its pad alone.
OBJECTS = {
    "box": ('type="box" size="0.015 0.046 0.015"', (0.0, 0.0, 0.0)),
    "capsule": ('type="capsule" size="0.02 0.14"', (0.5, 0.0, 0.0)),
    "sphere": ('type="sphere" size="0.03"', (-0.5, 0.0, 0.0)),
    "cylinder": ('type="cylinder" size="0.02 0.02"', (0.0, 0.5, 0.0)),
    "mesh": ('type="mesh" mesh="handle" euler="1.57 0 0"', (0.0, -0.5, 0.0)),
    # A mesh with broad flat faces, as soccer-v3's goal posts: C's search finds
    # several points on it where the handle's rounded faces give one.
    "flat_mesh": ('type="mesh" mesh="block"', (0.5, 0.5, 0.0)),
}
BLOCK = " ".join(
    f"{x} {y} {z}"
    for x in (-0.03, 0.03)
    for y in (-0.02, 0.02)
    for z in (-0.015, 0.015)
)
#: Distance ranges from the pad to its object (m) and poses drawn in each.
BUCKETS = {
    "within the margin": ((0.1e-3, 0.9e-3), 40),
    "just outside it": ((1.1e-3, 2.0e-3), 16),
    "penetrating": ((-1.0e-3, -0.1e-3), 16),
}
DEPTH_TOLERANCE = 3e-6
POINT_TOLERANCE = 1e-5  # primitive colliders: closed forms, float32 at < 0.7 m


def xml() -> str:
    handle = asset_path("objects", "meshes", "box", "boxhandle.stl")
    objects = "".join(
        f'<geom name="{name}" {geom} pos="{x} {y} {z}"/>'
        for name, (geom, (x, y, z)) in OBJECTS.items()
    )
    pads = "".join(
        f'<body name="pad_{name}" pos="{x} {y} {z + 0.3}"><freejoint/>'
        f'<geom name="pad_{name}" {PAD}/></body>'
        for name, (_, (x, y, z)) in OBJECTS.items()
    )
    return (
        f'<mujoco><asset><mesh name="handle" file="{handle}"/>'
        f'<mesh name="block" vertex="{BLOCK}"/></asset>'
        f"<worldbody>{objects}{pads}</worldbody></mujoco>"
    )


def geom(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def pad_contacts(model, data, name):
    """C's contacts between pad_name and its object at data's qpos: depths,
    and the deepest one's normal, from the object to the pad."""
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    con = data.contact[: data.ncon]
    obj, pad = geom(model, name), geom(model, f"pad_{name}")
    mine = np.array([{int(a), int(b)} == {obj, pad} for a, b in con.geom], bool)
    if not mine.any():
        return np.zeros(0), None
    deepest = np.flatnonzero(mine)[np.argmin(con.dist[mine])]
    sign = 1.0 if con.geom[deepest][0] == obj else -1.0
    return con.dist[mine], sign * con.frame[deepest][:3]


def place(model, data, name, quat, direction, target) -> float:
    """Moves pad_name in from afar along direction, towards its object's
    centre, until C's deepest contact is target deep (target under the
    margin); returns the depth reached."""
    obj, pad = geom(model, name), geom(model, f"pad_{name}")
    centre = model.geom_pos[obj]  # a mesh's, moved to its centre of mass
    address = model.jnt_qposadr[model.body(f"pad_{name}").jntadr[0]]

    def depth(t: float) -> float:
        data.qpos[address : address + 7] = np.r_[centre + t * direction, quat]
        return np.min(pad_contacts(model, data, name)[0], initial=np.inf)

    # In 0.5 mm steps, depths changing by at most a step each, to the first
    # pose deeper than target; then bisection between the last two. Deeper
    # than a step below target is no crossing: C's box-box collider reports
    # a deep contact in some separated poses, which this walks past.
    step = 5e-4
    high = model.geom_rbound[obj] + model.geom_rbound[pad] + 2 * MARGIN
    while high > step and not target - step <= depth(high - step) < target:
        high -= step
    low = high - step
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if depth(middle) < target else (low, middle)
    return depth(high)


def approach(rng: np.random.Generator, face_on: bool):
    """A pad orientation and the direction it comes from: any, or its broad
    face (normal: its y axis) square to an axis of the object, within
    2e-3 rad, as a gripper's pad meets an object (C's search turns the
    geoms by 1e-3 rad: either side of it)."""
    if not face_on:
        quat, direction = rng.normal(size=4), rng.normal(size=3)
        return quat / np.linalg.norm(quat), direction / np.linalg.norm(direction)
    direction = np.zeros(3)
    direction[rng.integers(3)] = rng.choice([-1.0, 1.0])
    to_direction, y_to_z, spin, tilt = (np.zeros(4) for _ in range(4))
    mujoco.mju_quatZ2Vec(to_direction, direction)
    mujoco.mju_axisAngle2Quat(y_to_z, np.array([1.0, 0, 0]), np.pi / 2)
    mujoco.mju_axisAngle2Quat(spin, np.array([0, 1.0, 0]), rng.uniform(0, 2 * np.pi))
    axis = rng.normal(size=3)
    mujoco.mju_axisAngle2Quat(tilt, axis / np.linalg.norm(axis), rng.uniform(0, 2e-3))
    quat = tilt  # tilt * to_direction * y_to_z * spin: the y axis to direction
    for factor in (to_direction, y_to_z, spin):
        product = np.zeros(4)
        mujoco.mju_mulQuat(product, quat, factor)
        quat = product
    return quat, direction


def poses(model: mujoco.MjModel, rng: np.random.Generator):
    """qpos for each pose (every pad placed) and each pose's bucket. A pad
    just outside the margin is placed within it, then moved out along the
    contact's normal: between convex geoms the distance grows by the move."""
    data = mujoco.MjData(model)
    qpos, buckets = [], []
    within = BUCKETS["within the margin"][0]
    for bucket, ((low, high), count) in BUCKETS.items():
        outside = low > MARGIN
        for i in range(count):
            for name in OBJECTS:
                quat, direction = approach(rng, face_on=i % 2 == 1)
                target = rng.uniform(*(within if outside else (low, high)))
                reached = place(model, data, name, quat, direction, target)
                if outside:
                    address = model.jnt_qposadr[model.body(f"pad_{name}").jntadr[0]]
                    normal = pad_contacts(model, data, name)[1]
                    move = rng.uniform(low, high) - reached
                    data.qpos[address : address + 3] += move * normal
                else:
                    assert low < reached < high, (name, bucket, reached)
            qpos.append(data.qpos.copy())
            buckets.append(bucket)
    return np.array(qpos), buckets


def by_object(model, geoms, dists, positions):
    """{object: (depths, points)} of one pose's contacts with the pads."""
    found = {}
    for name in OBJECTS:
        pair = {geom(model, name), geom(model, f"pad_{name}")}
        mine = [i for i, g in enumerate(geoms) if set(map(int, g)) == pair]
        found[name] = (np.asarray(dists)[mine], np.asarray(positions)[mine])
    return found


def detect():
    """C's and Warp's contacts in every pose, and the poses' buckets."""
    model = mujoco.MjModel.from_xml_string(xml())
    qpos, buckets = poses(model, np.random.default_rng(0))

    data = mujoco.MjData(model)
    c_side = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        con = data.contact[: data.ncon]
        c_side.append(by_object(model, con.geom, con.dist, con.pos))

    # This package's settings for Warp (mjx_env.load_mj_model).
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=32 * len(qpos))
    batch = jax.vmap(lambda q: warp_data.replace(qpos=q))(
        jnp.asarray(qpos, jnp.float32)
    )
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(warp_model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    world = np.asarray(impl.contact__worldid)[:n]
    geoms = np.asarray(impl.contact__geom)[:n]
    dists = np.asarray(impl.contact__dist)[:n]
    positions = np.asarray(impl.contact__pos)[:n]
    warp_side = [
        by_object(model, geoms[world == i], dists[world == i], positions[world == i])
        for i in range(len(qpos))
    ]
    return c_side, warp_side, buckets


@pytest.fixture(scope="module")
def contacts():
    return detect()


@pytest.mark.parametrize("name", list(OBJECTS))
def test_contact_starts_within_the_margin_as_in_c(contacts, name):
    """Catches a margin Warp ignores or zeroes (no contact within 1 mm), or
    counts twice (contacts beyond it)."""
    c_side, warp_side, buckets = contacts
    for c, warp, bucket in zip(c_side, warp_side, buckets, strict=True):
        assert (len(c[name][0]) > 0) == (bucket != "just outside it"), bucket
        assert (len(warp[name][0]) > 0) == (len(c[name][0]) > 0), bucket


@pytest.mark.parametrize("name", list(OBJECTS))
def test_contact_depth_as_in_c(contacts, name):
    """Catches a depth measured on the inflated geoms (1 mm off, in every
    pose). (A pair's margin is the sum of its geoms' margins in both C,
    engine_collision_driver.c, and Warp, collision_core.py; every object here
    has margin 0, so this test cannot tell a sum from a maximum.)

    Compared where C and Warp find as many points. On MuJoCo 4.1 both clip a
    cylinder's face to a polygon, and in one penetrating cylinder pose of 56
    Warp's float32 EPA lands on a face that clips to 2 points, 0.20 and 0.14
    mm deep, where C keeps 1 at 0.26 mm: the deepest point is then another
    contact, not the same one measured differently. Poses whose counts differ
    stay within test_searched_contact_points_as_in_c's 10% allowance."""
    c_side, warp_side, _ = contacts
    both = [
        (c[name][0], warp[name][0])
        for c, warp in zip(c_side, warp_side, strict=True)
        if len(c[name][0]) and len(warp[name][0])
    ]
    gaps = [abs(w.min() - c.min()) for c, w in both if len(c) == len(w)]
    assert len(gaps) >= 0.9 * len(both) and max(gaps) <= DEPTH_TOLERANCE


def touching(contacts, name):
    """(C's points, Warp's points) of each pose where C has a contact."""
    c_side, warp_side, _ = contacts
    return [
        (c[name][1], warp[name][1])
        for c, warp in zip(c_side, warp_side, strict=True)
        if len(c[name][1])
    ]


def nearest(points: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Each point's distance to the nearest of others."""
    return np.min(np.linalg.norm(points[:, None] - others[None], axis=-1), axis=1)


@pytest.mark.parametrize("name", ["box", "capsule", "sphere"])
def test_primitive_contact_points_as_in_c(contacts, name):
    """Catches a primitive collider (C's mjc_BoxBox, mjc_CapsuleBox,
    mjc_SphereBox; Warp's ports of them) dropping or moving the points that
    lie within the margin, as a margin ignored or zeroed per point would.
    One difference is known and allowed: on a box C 3.10 drops one corner of
    some contact patches, which Warp keeps (docs/differences.md)."""
    extra_allowed = 1 if name == "box" else 0
    for c, warp in touching(contacts, name):
        assert len(c) <= len(warp) <= len(c) + extra_allowed
        np.testing.assert_array_less(nearest(c, warp), POINT_TOLERANCE)


#: Points within 1 mm of the other side's, in either direction. On a flat
#: mesh face the search's perturbed points are the face's extreme vertices,
#: and Warp's EPA picks a neighbouring vertex, 0.5 to 1.4 cm away, for about
#: 6% of them (measured 0.938 and 0.945 on 56 poses, Warp CPU; an open
#: difference, docs/differences.md); the handle mesh and the cylinder are at
#: 0.99 to 1.00.
NEAR_FRACTION = {"cylinder": 0.95, "mesh": 0.95, "flat_mesh": 0.9}


@pytest.mark.parametrize("name", ["cylinder", "mesh", "flat_mesh"])
def test_searched_contact_points_as_in_c(contacts, name):
    """Catches C's multi-point search off for a margin (one point on a box or
    a mesh where C finds up to five), or run where C does not."""
    pairs = touching(contacts, name)
    counts_agree = [len(c) == len(warp) for c, warp in pairs]
    # Both ways: Warp's points lie by C's (none invented), and C's by Warp's
    # (none missed).
    warp_near_c = np.concatenate([nearest(warp, c) <= 1e-3 for c, warp in pairs])
    c_near_warp = np.concatenate([nearest(c, warp) <= 1e-3 for c, warp in pairs])
    assert np.mean(counts_agree) >= 0.9
    assert np.mean(warp_near_c) >= NEAR_FRACTION[name]
    assert np.mean(c_near_warp) >= NEAR_FRACTION[name]


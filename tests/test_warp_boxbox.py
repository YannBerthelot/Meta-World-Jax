"""MuJoCo Warp gives C MuJoCo 3.10's box-box contact points.

C MuJoCo 3.10's box-box collider (engine_collision_box.c) and MuJoCo Warp's
transcription of it differ in five places (warp_boxbox.py); patched, Warp
must find C's points. A cube (half-size 2 cm, Meta-World's objA) is set in
random poses of five kinds, on Meta-World's bin floor (the cube first, as in
Meta-World's models) or on a gripper pad (half-sizes 4.5 x 1.5 x 0.3 cm,
broad face up, the pad first):

- square: on the floor, turned under 0.6 deg about the vertical and up to
  12 mm deep, as Meta-World's resets push a cube into a bin wall: faces,
  where float32 rounding must not hand the axis to a parallel edge pair;
- band: square on a slab, its face past the slab's edge by under 1% of the
  slab, in powers of two so that C and Warp break the tie between the two
  faces alike: C keeps the closest corner there;
- turned: on the pad at any angle about the vertical (faces, the two
  rectangles clipped);
- tilted: 0.05 to 1.5 deg (the grasp's tilted faces, where C takes the
  edge-edge branch about half the time);
- any: any orientation (corners and edges).

Elsewhere the lowest corner is 0.1 to 2 mm deep and the centre over the box
or past its edges by up to half the cube. Both simulators detect the
contacts, and each pose's points are compared one for one.

Tolerances: float32 against float64 moves points by well under 1e-7 m here
(positions of order 0.1 m, divisions by the patch's determinant); 1e-6 m on
positions and depths is ten times that. A test of C's (u in [0, 1], a corner
inside the pad by a hair) can fall the other way in float32 and change a
pose's count, so 95% of the poses of each kind must match, not all.
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from mujoco import mjx

from metaworld_mjx.warp_boxbox import patch_warp_box_box

PAD = (0.045, 0.015, 0.003)
FLOOR = (0.1, 0.1, 0.005)  # Meta-World's bin floor
CUBE = 0.02
# Sizes and poses in powers of two, which float32 and float64 hold exactly.
SLAB = (2.0**-3, 2.0**-3, 2.0**-7)
BLOCK = 2.0**-6


def _scene(box, cube, cube_first):
    """A free cube and a fixed box; the first in id order is C's box 1."""
    cube_body = (
        f'<body><freejoint/><geom type="box" size="{cube} {cube} {cube}"/></body>'
    )
    fixed = f'<body><geom type="box" size="{box[0]} {box[1]} {box[2]}"/></body>'
    bodies = cube_body + fixed if cube_first else fixed + cube_body
    return (
        '<mujoco><option><flag nativeccd="disable"/></option>'
        f"<worldbody>{bodies}</worldbody></mujoco>"
    )


# The pad before the cube, as in Meta-World's models; the cube before the
# bin's floor and walls.
SCENES = {
    "pad": (_scene(PAD, CUBE, cube_first=False), PAD, CUBE),
    "floor": (_scene(FLOOR, CUBE, cube_first=True), FLOOR, CUBE),
    "exact": (_scene(SLAB, BLOCK, cube_first=False), SLAB, BLOCK),
}
POSES = 120  # a kind
TOLERANCE = 1e-6
# kind: (scene, seed)
KINDS = {
    "square": ("floor", 0),
    "band": ("exact", 1),
    "turned": ("pad", 2),
    "tilted": ("pad", 3),
    "any": ("pad", 4),
}


def _random_quat(rng, kind):
    if kind == "band":
        return np.array([1.0, 0.0, 0.0, 0.0])
    if kind == "any":
        quat = rng.normal(size=4)
        return quat / np.linalg.norm(quat)
    if kind == "square":  # a cube set against a wall, its faces turned a hair
        yaw = rng.uniform(-1e-2, 1e-2)
    else:
        yaw = rng.uniform(0, 2 * np.pi)
    tilt = np.radians(rng.uniform(0.05, 1.5)) if kind == "tilted" else 0.0
    tilt_axis = rng.uniform(0, 2 * np.pi)
    quat_yaw = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    quat_tilt = np.r_[
        np.cos(tilt / 2),
        np.sin(tilt / 2) * np.r_[np.cos(tilt_axis), np.sin(tilt_axis), 0.0],
    ]
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, quat_tilt, quat_yaw)
    return quat


def poses(rng, kind):
    """Free-joint configurations: the cube's lowest corner 0.1-2 mm deep
    (to 12 mm square, as Meta-World's resets push a cube into a bin wall),
    its centre over the box or past its edges by up to half the cube. In the
    band, the cube square on the slab, its -x face past the slab's edge by
    under 1% of the slab, where C keeps its closest corner; in powers of two,
    so that C and Warp break the tie between the two boxes' faces alike."""
    _, box, cube = SCENES[KINDS[kind][0]]
    out = []
    for _ in range(POSES):
        quat = _random_quat(rng, kind)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        half_height = cube * np.abs(mat.reshape(3, 3)[2]).sum()
        xy = rng.uniform(-1, 1, size=2) * (np.array(box[:2]) + 0.5 * cube)
        depth = rng.uniform(1e-4, 1.2e-2 if kind == "square" else 2e-3)
        if kind == "band":
            past = rng.integers(1, 10) * 2.0**-13  # 0.1-1.1 mm; 1% is 1.25 mm
            xy = np.array([-box[0] - past + cube, rng.integers(-16, 17) * 2.0**-8])
            depth = rng.integers(1, 9) * 2.0**-12
        out.append(np.r_[xy, box[2] + half_height - depth, quat])
    return np.array(out)


def c_contacts(model, qposes):
    data = mujoco.MjData(model)
    found = []
    for qpos in qposes:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        found.append(
            [
                (c.pos.copy(), c.dist, c.frame[:3].copy())
                for c in data.contact[: data.ncon]
            ]
        )
    return found


def warp_contacts(model, qposes):
    warp_model = mjx.put_model(model, impl="warp")
    warp_data = mjx.make_data(model, impl="warp", naconmax=16 * len(qposes))
    batch = jax.vmap(lambda q: warp_data.replace(qpos=q))(
        jnp.asarray(qposes, jnp.float32)
    )
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(warp_model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    world = np.asarray(impl.contact__worldid)[:n]
    pos, dist = np.asarray(impl.contact__pos)[:n], np.asarray(impl.contact__dist)[:n]
    return [
        list(zip(pos[world == i], dist[world == i], strict=True))
        for i in range(len(qposes))
    ]


def same_points(c, warp, tolerance=TOLERANCE) -> bool:
    """The same number of points, each of C's within tolerance of one of
    Warp's in position plus depth."""
    if len(c) != len(warp):
        return False
    for pos, dist, _ in c:
        gaps = [np.linalg.norm(pos - p) + abs(dist - d) for p, d in warp]
        if min(gaps) > tolerance:
            return False
    return True


def on_a_face_normal(geom_xmat, normal) -> bool:
    """Whether a contact normal is a face normal of either box: C's face
    branch gives one, its edge-edge branch a cross product of two edges."""
    axes = np.concatenate([mat.reshape(3, 3).T for mat in geom_xmat])
    return bool(np.max(np.abs(axes @ normal)) > 1 - 1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_cube_on_a_box_gets_c_mujocos_points(kind):
    """Catches each departure: square fails when float32 rounding picks an
    edge axis (one point for C's four), tilted without C's incident corners
    (points off C's), band without C's closest corner (4 points for C's 5),
    and band and turned without mjc_BoxBox's filter (corners C drops)."""
    assert patch_warp_box_box()
    scene, seed = KINDS[kind]
    model = mujoco.MjModel.from_xml_string(SCENES[scene][0])
    qposes = poses(np.random.default_rng(seed), kind)
    c = c_contacts(model, qposes)
    touching = [i for i, points in enumerate(c) if points]
    warp = warp_contacts(model, qposes[touching])
    matches = [same_points(c[i], w) for i, w in zip(touching, warp, strict=True)]
    assert np.mean(matches) >= 0.95, (
        np.mean(matches),
        np.flatnonzero(~np.array(matches)),
    )

    # The kinds reach the branches they are meant to.
    data = mujoco.MjData(model)
    edge_branch = []
    for i in touching:
        data.qpos[:] = qposes[i]
        mujoco.mj_kinematics(model, data)
        edge_branch.append(not on_a_face_normal(data.geom_xmat, c[i][0][2]))
    assert len(touching) > 0.4 * POSES
    if kind in ("square", "band", "turned"):
        assert not any(edge_branch)
    if kind == "tilted":
        assert np.mean(edge_branch) > 0.3
    if kind == "band":  # C keeps the closest corner, past the slab's edge
        assert all(any(p[0] < -SLAB[0] for p, _, _ in c[i]) for i in touching)


def held_cube_states(seed: int, steps: int = 160):
    """Meta-World's bin-picking expert on C MuJoCo, and the states along it
    where both pads touch the cube, with C's pad-cube contacts (the geom
    margins zeroed, as metaworld-mjx's are)."""
    import copy

    from metaworld import env_dict, policies

    env = env_dict.ALL_V3_ENVIRONMENTS["bin-picking-v3"]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    # metaworld-mjx's settings (margins zeroed): its pads then press into the
    # cube, where Meta-World's stop at their 1 mm margin.
    env.model.geom_margin[:] = 0.0
    env.seed(seed)
    env._freeze_rand_vec = False
    env.reset()
    rand_vec = env._last_rand_vec.copy()
    env._freeze_rand_vec = True
    obs, _ = env.reset()
    policy = policies.ENV_POLICY_MAP["bin-picking-v3"]()
    model = copy.deepcopy(env.model)
    data = mujoco.MjData(model)
    body = model.body("objA").id  # the cube: a visual box and a colliding one
    cube = next(
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == body and model.geom_contype[g]
    )
    pads = [(model.geom(name).id, cube) for name in ("rightpad_geom", "leftpad_geom")]
    rows = []
    for _ in range(steps):
        obs, *_ = env.step(policy.get_action(obs))
        data.qpos[:] = env.data.qpos
        data.mocap_pos[:] = env.data.mocap_pos
        data.mocap_quat[:] = env.data.mocap_quat
        mujoco.mj_forward(model, data)
        found = {pair: [] for pair in pads}
        for c in data.contact[: data.ncon]:
            pair = (min(c.geom1, c.geom2), max(c.geom1, c.geom2))
            if pair in found:
                found[pair].append((c.pos.copy(), c.dist, c.frame[:3].copy()))
        if all(found.values()):
            rows.append(
                (env.data.qpos.copy(), env.data.mocap_pos.copy(),
                 env.data.mocap_quat.copy(), found)
            )  # fmt: skip
    return rand_vec, rows


def test_held_cube_gets_c_mujocos_pad_points():
    """Catches the grasp's 4+4 pad points where C 3.10 finds 4+3: with the
    extra point bin-picking-v3's expert grasped for twice as long (median 170
    steps to success against Meta-World's 114-118). Arm kinematics in
    float32 moves the pads by up to ~1e-6 m, so positions and depths are
    compared at 1e-5 m, and 90% of the pad-cube pairs must match."""
    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    rand_vec, rows = held_cube_states(seed=0)
    assert len(rows) > 20
    counts = [len(points) for *_, found in rows for points in found.values()]
    assert min(counts) < 4  # C drops a corner of the tilted pad's patch

    port = make(
        "bin-picking-v3",
        config=SawyerXYZConfig(partially_observable=False, naconmax=64 * len(rows)),
    )
    state = jax.jit(port.reset)(jax.random.key(0), jnp.asarray(rand_vec))
    qpos, mocap_pos, mocap_quat = (
        jnp.asarray(np.array([row[i] for row in rows]), jnp.float32) for i in range(3)
    )
    batch = jax.vmap(
        lambda q, p, r: state.data.replace(qpos=q, mocap_pos=p, mocap_quat=r)
    )(qpos, mocap_pos, mocap_quat)
    impl = jax.jit(jax.vmap(lambda d: mjx.forward(state.model, d)))(batch)._impl
    n = int(np.asarray(impl.nacon).reshape(-1)[0])
    world = np.asarray(impl.contact__worldid)[:n]
    geoms = np.sort(np.asarray(impl.contact__geom)[:n], axis=1)
    pos, dist = np.asarray(impl.contact__pos)[:n], np.asarray(impl.contact__dist)[:n]

    matches = []
    for i, (*_, found) in enumerate(rows):
        for pair, c in found.items():
            mine = (world == i) & (geoms[:, 0] == pair[0]) & (geoms[:, 1] == pair[1])
            warp = list(zip(pos[mine], dist[mine], strict=True))
            matches.append(
                len(c) == len(warp)
                and all(
                    min(np.linalg.norm(p - q) + abs(d - e) for q, e in warp) <= 1e-5
                    for p, d, _ in c
                )
            )
    assert np.mean(matches) >= 0.9, np.mean(matches)

"""A cylinder's side edge for MuJoCo Warp, placed as C MuJoCo places it.

When a cylinder's side meets a face (a gripper pad on a mug, a claw on a peg),
both C MuJoCo 4.1 and MuJoCo Warp 4.1 clip the side line against the face for
up to two points (mjc_multicontact, edge against face). C builds that line at
the azimuth of the face's normal (cylinderEdge); Warp builds it through the
support vertex GJK/EPA returned (_set_edge). Where the face meets the side
near the cap's rim, the float32 EPA normal tilts a degree or two, which moves
Warp's line about 1 mm round the side: on coffee-push's grasp, C's line falls
just outside the pad's face and keeps one contact, Warp's just inside and
keeps two (tests/test_warp_cylinder_edge.py). Two points a pad hold the mug
where C lets it slip: expert return 4,436 against Meta-World's 2,478 on 256
episodes.

This rebuilds MuJoCo Warp's multicontact from its own source with C's
construction for cylinder edges, insertions checked to match exactly once.
Applied only on the MuJoCo release it was checked on, before Warp has built a
convex kernel, and before warp_flush, which reads the patched multicontact.
"""

from __future__ import annotations

import inspect
import linecache
import warnings

import mujoco
from mujoco.mjx.third_party.mujoco_warp._src import collision_convex, collision_gjk

#: MuJoCo releases (major, minor) whose multicontact was read and patched.
CHECKED_RELEASES = ((4, 1),)

#: C's cylinderEdge (engine_collision_gjk.c): the side line facing ``normal``.
_CYLINDER_EDGE = """
@wp.func
def _cylinder_edge(mat: wp.mat33, pos: wp.vec3, size: wp.vec3, normal: wp.vec3, face_out: wp.array[wp.vec3]) -> int:
  axis = mat[:, 2]
  proj = normal - axis * wp.dot(normal, axis)
  n = wp.norm_l2(proj)
  if n < MINVAL:
    return 0
  center = pos - proj * (size[0] / n)
  face_out[0] = center - axis * size[1]
  face_out[1] = center + axis * size[1]
  return 2

"""


def _edge(k: int, other: str) -> tuple[str, str]:
    anchor = f"    nface{k} = _set_edge(v{k}, endvert, i, face{k})\n"
    replacement = (
        f"    if geomtype{k} == GeomType.CYLINDER:\n"
        f"      nface{k} = _cylinder_edge(geom{k}.rot, geom{k}.pos, geom{k}.size, {other}[j], face{k})\n"
        f"      if nface{k} == 0:\n"
        f"        return 1, witness1, witness2, dists\n"
        f"    else:\n  {anchor}"
    )
    return anchor, replacement


_EDITS = (_edge(1, "n2"), _edge(2, "n1"))
_applied = False


def patch_warp_cylinder_edge() -> bool:
    """Gives MuJoCo Warp C's cylinder side edges. Returns whether it holds;
    False, with a warning, on an unchecked MuJoCo release."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in CHECKED_RELEASES:
        warnings.warn(
            f"metaworld-mjx's cylinder edges for MuJoCo Warp are off: they were"
            f" checked on MuJoCo 4.1, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    source = inspect.getsource(collision_gjk.multicontact.func)
    for anchor, replacement in _EDITS:
        if source.count(anchor) != 1:
            raise RuntimeError(f"MuJoCo Warp's multicontact changed: {anchor!r}")
        source = source.replace(anchor, replacement)
    source = _CYLINDER_EDGE + source
    filename = f"<metaworld_mjx: {collision_gjk.__file__}, cylinder edge patched>"
    # Warp reads a function's source through inspect, which reads linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(vars(collision_gjk))
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 (Warp's own source)
    collision_gjk.multicontact = namespace["multicontact"]
    collision_convex.multicontact = namespace["multicontact"]
    _applied = True
    return True

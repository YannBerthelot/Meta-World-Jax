"""C MuJoCo 3.10's box-box contact points, for MuJoCo Warp.

A deliberate workaround, as warp_multiccd.py is. MuJoCo Warp's box-box
collider (collision_primitive_core.box_box) transcribes C MuJoCo's
(engine_collision_box.c, _boxbox and mjc_BoxBox) but departs from it in five
places, which this module puts back as C 3.10 has them (line numbers are
3.10.0's; 3.11 has the same file):

1. The axis (707). An edge-edge axis replaces the best face axis only when
   its separation is smaller by a relative 1e-12, so that an edge axis
   parallel to a face axis, which separates the boxes as much up to
   rounding, does not take over. In Warp's float32 the factor (1 - 1e-12) is
   1, and rounding decides: a cube set square against a bin wall went to the
   edge-edge branch, where item 2 leaves it one point (C: 4) and it slid at
   the first step. Here the edge axis must win by float32's rounding of the
   separations: 4 units of 2^-23 of their largest term (2e-8 m for a pad on
   the cube, under float32's resolution of the pad's position, 6e-8 m; C's
   edge axes win by less in 3% of the grasp's edge-edge states). C's margin
   is relative to the depth, so a few micrometres deep C itself hands the
   axis to a parallel edge pair by float64 rounding (a cube on the bin floor
   at 6 of 64 bin-picking resets: 3 points, 4 here); float32 cannot follow.
2. Edge-edge contact, the reference face's corners (1219-1270). C holds the
   determinant of the incident face's projected edges in c1 (1219) and
   divides each corner's u, v by it (1229-1230); once a corner passes that
   test, c1 is overwritten with the corner's squared distance (1260), and
   the later corners are tested against that scale. Warp keeps the two
   apart. This is a quirk of C's, copied on purpose: on a gripper pad tilted
   on Meta-World's cube it drops a corner (4+3 points for C, 4+4 for Warp),
   and with the extra point bin-picking-v3's expert grasps for twice as
   long (docs/differences.md). C 3.12 rewrote the collider.
3. Edge-edge contact, the incident face's corners (1271-1322). C tests and
   clamps their projections onto the reference face (ppts2, 1143) and puts
   the point halfway between the corner and that clamped projection (1305-
   1315); Warp tests the corners themselves and halves the clamp twice. With
   no edge crossing and no face corner found (nl == nf == 0, 1281) C keeps
   every corner that passes the depth test; Warp only those over the face.
4. Face contact, the incident box's corners (927-941). C always keeps the
   closest corner (its bounds test is under ``if (i)``); Warp only when it
   is over the reference face.
5. mjc_BoxBox (1351-1414). C drops a point outside one box (its size plus
   margin, 1% larger) unless it is inside the other (1% smaller), and a point
   at exactly the position of a later one, then keeps the first 8. Warp keeps
   every point. Warp's buffer for the points before that filter grows from
   8 to 16 (C's holds 50), as the closest corner of item 4 can make a ninth.

The patch rebuilds box_box and its contact-writing wrapper from Warp's own
source, with edits whose anchors must match exactly once, and puts the
rebuilt wrapper in Warp's table of primitive colliders. It is applied only
on the MuJoCo releases whose C and Warp colliders were read
(CHECKED_RELEASES) and only before Warp has built its primitive collision
kernel in the process; remove it once MuJoCo Warp follows C 3.12's collider
and the oracle moves there.
"""

from __future__ import annotations

import inspect
import linecache
import warnings

import mujoco
import warp as wp
from mujoco.mjx.third_party.mujoco_warp._src import (
    collision_primitive,
    collision_primitive_core,
)
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType

#: MuJoCo releases (major, minor) whose box-box colliders were read: C's
#: engine_collision_box.c and Warp's box_box are the same on 3.10 and 3.11.
#: The patched collider was checked against C MuJoCo 3.10
#: (tests/test_warp_boxbox.py).
CHECKED_RELEASES = ((3, 10), (3, 11))

# C MuJoCo 3.10, mjc_BoxBox: kRemoveRatio, the relative width of the band
# around a box's surface in which a point is neither outside nor inside.
REMOVE_RATIO = 1.01
# Item 1: by how much, relative to the largest term of the separations, an
# edge axis must beat the best face axis.
TIE_RELATIVE = 4.0 * 2.0**-23
# Points kept before mjc_BoxBox's filter: 8 edge crossings and the closest
# corner, with room for coincident crossings at a corner.
RAW_POINTS = 16


class vec16f(wp.types.vector(length=RAW_POINTS, dtype=wp.float32)):
    pass


class vec16i(wp.types.vector(length=RAW_POINTS, dtype=wp.int32)):
    pass


class mat163f(wp.types.matrix(shape=(RAW_POINTS, 3), dtype=wp.float32)):
    pass


@wp.func
def outside_box(point: wp.vec3, pos: wp.vec3, rot: wp.mat33, size: wp.vec3) -> int:
    """C's mju_outsideBox at mjc_BoxBox's ratio: 1 outside the box inflated
    by REMOVE_RATIO, -1 inside it deflated by REMOVE_RATIO, 0 in between."""
    local = wp.transpose(rot) @ (point - pos)
    big = size * REMOVE_RATIO
    if (
        wp.abs(local[0]) > big[0]
        or wp.abs(local[1]) > big[1]
        or wp.abs(local[2]) > big[2]
    ):
        return 1
    small = size / REMOVE_RATIO
    if (
        wp.abs(local[0]) < small[0]
        and wp.abs(local[1]) < small[1]
        and wp.abs(local[2]) < small[2]
    ):
        return -1
    return 0


# (anchor in box_box's source, replacement); each anchor must match once.
_BOX_BOX_EDITS = (
    # 1. C's tie-break between face and edge-edge axes, at float32's rounding.
    (
        "  # Second test: consider cross products of boxes' edges\n",
        "  tie = TIE_RELATIVE * wp.max(\n"
        "    wp.max(wp.abs(pos21)), wp.max(wp.max(box1_size), wp.max(box2_size))\n"
        "  )\n"
        "  # Second test: consider cross products of boxes' edges\n",
    ),
    (
        "      if c3 < separation * (1.0 - 1e-12):\n",
        "      if c3 < separation - tie:\n",
    ),
    # 5. Room for every point C finds before its filter.
    (
        "  points = mat83f()\n  depth = vec8f()\n  max_con_pair = 8\n",
        "  points = mat163f()\n  depth = vec16f()\n  max_con_pair = 16\n",
    ),
    # 4. Face contact: C keeps the closest corner (i == 0) unconditionally.
    (
        "      if tmpv[0] > -lx and tmpv[0] < lx and tmpv[1] > -ly and tmpv[1] < ly:\n",
        (
            "      if i == 0 or (\n"
            "        tmpv[0] > -lx and tmpv[0] < lx\n"
            "        and tmpv[1] > -ly and tmpv[1] < ly\n"
            "      ):\n"
        ),
    ),
    # 3. Edge-edge contact: keep the projected incident corners (C's ppts2).
    ("    pu = mat43f()\n", "    pu = mat43f()\n    ppts2 = mat43f()\n"),
    (
        "      points[i] -= rnorm * c_scl\n",
        "      points[i] -= rnorm * c_scl\n      ppts2[i] = points[i]\n",
    ),
    # 2. Edge-edge contact: C's c1, divisor of the later corners' u and v,
    # becomes this corner's squared distance (C quirk, copied on purpose).
    (
        "      tc1 = wp.length_sq(vtmp2)\n",
        "      tc1 = wp.length_sq(vtmp2)\n      C = safe_div(1.0, tc1)\n",
    ),
    # 3. Edge-edge contact: the incident corners as C tests and places them.
    (
        """\
      x = pu[i, 0]
      y = pu[i, 1]
      if nl == 0 and nf != 0:
        if (x < -lx or x > lx) and (y < -ly or y > ly):
          continue
      elif x < -lx or x > lx or y < -ly or y > ly:
        continue

      c1 = wp.float32(0)

      for j in range(2):
        if pu[i, j] < -s[j]:
          c1 += (pu[i, j] + s[j]) * (pu[i, j] + s[j])
        elif pu[i, j] > s[j]:
          c1 += (pu[i, j] - s[j]) * (pu[i, j] - s[j])

      c1 += pu[i, 2] * innorm * pu[i, 2] * innorm

      if pu[i, 2] > 0 and c1 > margin * margin:
        continue

      tmp_p = wp.vec3(pu[i, 0], pu[i, 1], 0.0)

      for j in range(2):
        if pu[i, j] < -s[j]:
          tmp_p[j] = -s[j] * 0.5
        elif pu[i, j] > s[j]:
          tmp_p[j] = +s[j] * 0.5

      tmp_p += pu[i]
      points[n] = tmp_p * 0.5
""",
        """\
      x = ppts2[i, 0]
      y = ppts2[i, 1]
      if nl == 0:
        if nf != 0:
          if (x < -lx or x > lx) and (y < -ly or y > ly):
            continue
      elif x < -lx or x > lx or y < -ly or y > ly:
        continue

      c1 = wp.float32(0)

      for j in range(2):
        if ppts2[i, j] < -s[j]:
          c1 += (ppts2[i, j] + s[j]) * (ppts2[i, j] + s[j])
        elif ppts2[i, j] > s[j]:
          c1 += (ppts2[i, j] - s[j]) * (ppts2[i, j] - s[j])

      c1 += pu[i, 2] * innorm * pu[i, 2] * innorm

      if pu[i, 2] > 0 and c1 > margin * margin:
        continue

      tmp_p = wp.vec3(ppts2[i, 0] * 0.5, ppts2[i, 1] * 0.5, 0.0)

      for j in range(2):
        if ppts2[i, j] < -s[j]:
          tmp_p[j] = -s[j] * 0.5
        elif ppts2[i, j] > s[j]:
          tmp_p[j] = +s[j] * 0.5

      points[n] = tmp_p + 0.5 * pu[i]
""",
    ),
    # 5. mjc_BoxBox's filter, then the first 8 points left.
    (
        """\
  contact_count = n

  # Copy contact data to output matrices
  for i in range(contact_count):
    points[i, 2] += hz
    pos = rw @ points[i] + pw
    contact_dist[i] = depth[i]
    contact_pos[i] = pos
    contact_normals[i] = normal

  return contact_dist, contact_pos, contact_normals
""",
        """\
  for i in range(n):
    points[i, 2] += hz
    points[i] = rw @ points[i] + pw

  drop = vec16i()
  size1 = box1_size + wp.vec3(margin)
  size2 = box2_size + wp.vec3(margin)
  for i in range(n):
    out1 = outside_box(points[i], box1_pos, box1_rot, size1)
    out2 = outside_box(points[i], box2_pos, box2_rot, size2)
    if (out1 == 1 and out2 != -1) or (out2 == 1 and out1 != -1):
      drop[i] = 1
  for i in range(n - 1):
    if drop[i] == 0:
      for j in range(i + 1, n):
        if drop[j] == 0:
          if (
            points[i, 0] == points[j, 0]
            and points[i, 1] == points[j, 1]
            and points[i, 2] == points[j, 2]
          ):
            drop[i] = 1
            break

  kept = int(0)
  for i in range(n):
    if drop[i] == 0 and kept < 8:
      contact_dist[kept] = depth[i]
      contact_pos[kept] = points[i]
      contact_normals[kept] = normal
      kept += 1

  return contact_dist, contact_pos, contact_normals
""",
    ),
)

_applied = False


def _rebuild(module, function, name: str, edits, extra: dict):
    """A Warp function rebuilt from its source with edits, under a new name."""
    source = inspect.getsource(function.func)
    for anchor, replacement in edits:
        if source.count(anchor) != 1:
            raise RuntimeError(f"MuJoCo Warp's {name} source changed: {anchor!r}")
        source = source.replace(anchor, replacement)
    source = source.replace(f"def {function.func.__name__}(", f"def {name}(", 1)
    filename = f"<metaworld_mjx: {module.__file__}, {name}>"
    # Warp reads a function's source through inspect, which reads linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(vars(module))
    namespace.update(extra)
    exec(compile(source, filename, "exec"), namespace)
    return namespace[name]


def patch_warp_box_box() -> bool:
    """Gives MuJoCo Warp's box-box collider C MuJoCo 3.10's contact points.
    Returns whether it holds; False, with a warning, on an unchecked MuJoCo
    release or once Warp has built its primitive collider in this process."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in CHECKED_RELEASES:
        warnings.warn(
            f"metaworld-mjx's C box-box contacts for MuJoCo Warp are off: they"
            f" were checked on MuJoCo 3.10 and 3.11, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    pair = (GeomType.BOX, GeomType.BOX)
    if pair in collision_primitive._PRIMITIVE_COLLISION_TYPES:
        warnings.warn(
            "metaworld-mjx's C box-box contacts for MuJoCo Warp are off: Warp"
            " built its primitive collider in this process before"
            " metaworld_mjx's first environment.",
            stacklevel=2,
        )
        return False
    box_box = _rebuild(
        collision_primitive_core,
        collision_primitive_core.box_box,
        "box_box_c310",
        _BOX_BOX_EDITS,
        {
            "mat163f": mat163f,
            "vec16f": vec16f,
            "vec16i": vec16i,
            "outside_box": outside_box,
            "TIE_RELATIVE": TIE_RELATIVE,
        },
    )
    wrapper = _rebuild(
        collision_primitive,
        collision_primitive._PRIMITIVE_COLLISIONS[pair],
        "box_box_wrapper_c310",
        (
            (
                "  dist, pos, normal = box_box(\n",
                "  dist, pos, normal = box_box_c310(\n",
            ),
        ),
        {"box_box_c310": box_box},
    )
    collision_primitive._PRIMITIVE_COLLISIONS[pair] = wrapper
    _applied = True
    return True

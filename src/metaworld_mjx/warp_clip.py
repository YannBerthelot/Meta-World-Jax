"""C MuJoCo's edge clipping in multi-point contacts, for MuJoCo Warp.

A deliberate workaround, as warp_gjk.py is. Between a box or mesh and a box
or mesh, both C MuJoCo 3.10 and MuJoCo Warp clip one geom's contact face
against the other's (polygonClip, engine_collision_gjk.c:1616-1740;
_polygon_clip, collision_gjk.py). When the clipped feature is an edge (two
vertices), the clip walks it as a closed polygon, P to Q and Q back to P, and
returns each end twice. C then keeps the edge's two most distant points
(lines 1708-1731, "if the face is an edge, remove potential duplicates");
MuJoCo Warp keeps all four. Each point is a contact, so Warp put two
coincident contacts at each end of the edge where C has one: in
door-unlock-v3 the hand's mesh pressing the lock's box edge-on got 4 points
for C's 2 in 26 of 129 states (tools/contact_pairs.py).

This rebuilds Warp's _polygon_clip from its source with C's pruning inserted
where C has it (after the quadrilateral pruning of a polygon of more than
four points), the anchor checked to match exactly once, and rebinds it in
collision_gjk before Warp builds a convex kernel; multicontact calls it by
name. Applied only on the MuJoCo release it was checked on
(warp_gjk.CHECKED_RELEASES); remove it once MuJoCo Warp prunes edges as C.
"""

from __future__ import annotations

import warnings

import mujoco
from mujoco.mjx.third_party.mujoco_warp._src import collision_gjk

from metaworld_mjx.warp_gjk import CHECKED_RELEASES, _convex_kernel_built, _rebuilt

# (anchor in Warp's _polygon_clip source, its replacement)
_POLYGON_CLIP = (
    (
        "  # no pruning needed\n",
        """  # C: an edge clipped as a polygon returns its ends twice; keep its two
  # most distant points.
  if nface2 == 2 and npolygon > 2:
    best1 = int(0)
    best2 = int(1)
    farthest = float(0.0)
    for i in range(npolygon):
      for j in range(i + 1, npolygon):
        diff = polygon_out[j] - polygon_out[i]
        d2 = wp.dot(diff, diff)
        if d2 > farthest:
          farthest = d2
          best1 = i
          best2 = j
    witness2[0] = polygon_out[best1]
    witness1[0] = witness2[0] - dir
    witness2[1] = polygon_out[best2]
    witness1[1] = witness2[1] - dir
    return 2, witness1, witness2

  # no pruning needed
""",
    ),
)

_applied = False


def patch_warp_edge_clip() -> bool:
    """Gives MuJoCo Warp's polygon clipping C MuJoCo's pruning of an edge.
    Returns whether it holds; False, with a warning, on an unchecked MuJoCo
    release or once Warp has built a convex kernel in this process."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in CHECKED_RELEASES:
        warnings.warn(
            f"metaworld-mjx's edge clipping for MuJoCo Warp is off: it was"
            f" checked on MuJoCo 3.10, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    if _convex_kernel_built():
        warnings.warn(
            "metaworld-mjx's edge clipping for MuJoCo Warp is off: Warp built its"
            " convex collider in this process before metaworld_mjx was imported.",
            stacklevel=2,
        )
        return False
    collision_gjk._polygon_clip = _rebuilt("_polygon_clip", _POLYGON_CLIP, {})
    _applied = True
    return True

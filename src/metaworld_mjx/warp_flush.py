"""Flush contacts for MuJoCo Warp: faces that touch exactly, as in C MuJoCo.

A deliberate workaround, as warp_multiccd.py is. In the three button-press
tasks the button's cylinder (radius 0.026) slides between two housing boxes
whose faces are 0.052 apart: zero clearance, no margin. C MuJoCo, in float64,
places both at exactly zero clearance (or one float64 unit off it) and its
GJK reaches its 1e-6 tolerance; EPA then returns a depth of 1e-12 to 1e-8 m
and C keeps the contact, about five points a box (docs/differences.md).
float32 cannot resolve a zero gap, and MuJoCo Warp's GJK on the cylinder's
curved side stalls 1.5 to 1.8 micrometres from the origin, above the
tolerance, with its direction tilted by float32 rounding: no contact, ever.
The contacts carry up to 58 N, so their friction acts on the button.

For convex pairs with a curved geom (any pair but box or mesh on box or
mesh, which GJK resolves on vertices), this runs C's contact search on both
geoms grown by FLUSH_SKIN (10 micrometres), as Warp grows them for a margin:
flush faces then overlap by the skin, which float32 GJK and EPA find.
Inflating a convex shape adds the skin to every penetration depth and keeps
the normal, so the depth less the skin is the contact's depth. A pair is
kept when that depth is below the float32 rounding of the contact's
coordinates (FLUSH_ULPS units in the last place of the largest; 4.8e-7 m at
1 m): touching for all float32 can tell. That rounding is the only change
of rule, so a pair 1 micrometre apart stays apart. The multi-point search
(warp_multiccd) runs from the geoms without the skin, as C's does.

This rebuilds the CCD kernel builder warp_multiccd made, from its own
source, with insertions checked to match exactly once. Applied only on the
MuJoCo release it was checked on (warp_multiccd.CHECKED_RELEASES), after
warp_multiccd and before Warp has built a convex kernel; remove it once
MuJoCo Warp resolves flush contacts.
"""

from __future__ import annotations

import inspect
import linecache
import warnings

import mujoco
import numpy as np
import warp as wp
from mujoco.mjx.third_party.mujoco_warp._src import collision_convex, warp_util
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType

from metaworld_mjx import warp_multiccd

#: How much each geom of a curved pair grows for the search, metres. Above
#: the 1.5-1.8e-6 m where float32 GJK stalls on flush faces, and far below
#: any geom (the smallest in Meta-World is millimetres).
FLUSH_SKIN = 1e-5
#: float32 units in the last place, of the contact's largest coordinate,
#: within which a pair touches.
FLUSH_ULPS = 4.0
#: EPA's tolerance on the skinned geoms, metres. EPA stops within its
#: tolerance of the depth, and opt.ccd_tolerance (1e-6) is wider than the
#: rounding this rule resolves: with it, flush faces measured 8e-7 m apart.
FLUSH_EPA_TOLERANCE = 1e-8
FLOAT32_EPS = float(np.finfo(np.float32).eps)


def skinned_pair(geomtype1: int, geomtype2: int) -> bool:
    """Whether the pair has a curved geom: not a box or mesh on a box or mesh."""
    polytopes = (GeomType.BOX, GeomType.MESH)
    return not (geomtype1 in polytopes and geomtype2 in polytopes)


@wp.func
def flush_tolerance(w1: wp.vec3, w2: wp.vec3) -> float:
    """float32's rounding of the contact's coordinates: FLUSH_ULPS ulp of the
    largest coordinate of its two witness points."""
    largest = float(0.0)
    for i in range(3):
        largest = wp.max(largest, wp.max(wp.abs(w1[i]), wp.abs(w2[i])))
    return FLUSH_ULPS * FLOAT32_EPS * largest


# (anchor in the CCD kernel builder's source, text inserted before it)
_INSERTIONS = (
    (
        "  @wp.func\n  def eval_ccd_write_contact(\n",
        "  skinned = skinned_pair(geomtype1, geomtype2)\n\n",
    ),
    # Where Warp is about to drop a pair it found apart (or EPA could not
    # place): the search again on the skinned geoms, as given (warp_multiccd
    # keeps them for its own search). A pair Warp keeps is left as it was.
    (
        "    if wp.static(NEW_GAP_SEMANTICS):\n      if dist >= gap and pairid[1] == -1:\n",
        """    if wp.static(skinned):
      if pairid[1] == -1 and dist >= cutoff:
        skin1 = geom1_given
        skin2 = geom2_given
        skin1.margin = margin + FLUSH_SKIN
        skin2.margin = margin + FLUSH_SKIN
        needs_epa, dist, ncollision, w1, w2, gjk_result, skin1, skin2 = gjk_phase(
          opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]], cutoff,
          gjk_iterations, skin1, skin2, geomtype1, geomtype2, x1, x2,
        )
        if needs_epa:
          if ccdid < 0:
            ccdid = wp.atomic_add(nccd_in, geomgeomid, 1)
          if ccdid >= naccdmax_in:
            wp.printf("CCD overflow - please increase naccdmax to %u\\n", ccdid)
            return 0
          dist, ncollision, w1, w2, _ = epa_phase(
            FLUSH_EPA_TOLERANCE,
            epa_iterations, gjk_result, skin1, skin2, geomtype1, geomtype2,
            epa_vert_in[ccdid], epa_vert_index_in[ccdid], epa_face_in[ccdid],
            epa_pr_in[ccdid], epa_norm2_in[ccdid], epa_horizon_in[ccdid],
          )
        # The skin off again; a pair within the rounding goes one ulp inside
        # the cutoff, where Warp keeps contacts.
        dist += FLUSH_SKIN
        if dist < cutoff + flush_tolerance(w1, w2):
          dist = wp.min(dist, cutoff - flush_tolerance(w1, w2) / FLUSH_ULPS)

""",
    ),
)

_applied = False


def patch_warp_flush_contacts() -> bool:
    """Gives MuJoCo Warp's convex collider C's contacts between flush faces.
    Returns whether it holds; False, with a warning, on an unchecked MuJoCo
    release, without warp_multiccd, or once Warp has built a convex kernel."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in (
        warp_multiccd.CHECKED_RELEASES
    ):
        warnings.warn(
            f"metaworld-mjx's flush contacts for MuJoCo Warp are off: they were"
            f" checked on MuJoCo 3.10, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    builder = collision_convex.ccd_kernel_builder
    if not warp_multiccd.patch_warp_convex_search() or any(
        key[-1] == hash(builder.__name__) for key in warp_util._KERNEL_CACHE
    ):
        warnings.warn(
            "metaworld-mjx's flush contacts for MuJoCo Warp are off: they need"
            " the multi-point search, before Warp builds its convex collider.",
            stacklevel=2,
        )
        return False
    source = inspect.getsource(builder)
    for anchor, text in _INSERTIONS:
        if source.count(anchor) != 1:
            raise RuntimeError(f"The CCD kernel builder changed: {anchor!r}")
        source = source.replace(anchor, text + anchor)
    name = "ccd_kernel_builder_c_flush"  # its own key in Warp's kernel cache
    source = source.replace(f"def {builder.__name__}(", f"def {name}(", 1)
    filename = f"<metaworld_mjx: {collision_convex.__file__}, flush patched>"
    # Warp reads a kernel's source through inspect, which reads linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(getattr(builder, "__wrapped__", builder).__globals__)
    namespace.update(
        skinned_pair=skinned_pair,
        flush_tolerance=flush_tolerance,
        FLUSH_SKIN=FLUSH_SKIN,
        FLUSH_ULPS=FLUSH_ULPS,
        FLUSH_EPA_TOLERANCE=FLUSH_EPA_TOLERANCE,
    )
    exec(compile(source, filename, "exec"), namespace)
    collision_convex.ccd_kernel_builder = namespace[name]
    _applied = True
    return True

"""Shallow overlaps of curved geoms for MuJoCo Warp, as C MuJoCo finds them.

A deliberate workaround. MuJoCo Warp 4.1's float32 GJK on a curved geom (a
cylinder's side or cap edge, a capsule) can stall 1 to 2.5 micrometres from
the origin, above its 1e-6 tolerance, so gjk_phase never asks for EPA and the
pair is dropped: a cylinder resting 1 to 8 micrometres deep in a box gets no
contact in 9 of 150 poses (tests/test_warp_multiccd.py) where C finds one.

For convex pairs with a curved geom (any pair but box or mesh on box or
mesh, which GJK resolves on vertices) that Warp is about to drop, this
searches again with both geoms grown by FLUSH_SKIN (0.1 mm), as Warp grows
them for a margin, and runs GJK and EPA on the grown shapes. Inflating a
convex shape adds the skin to every depth and keeps the normal, so the depth
less the skin is the contact's. The pair is kept, as one contact, only when
it overlaps by more than float32's rounding of the contact's world
coordinates (FLUSH_ULPS units in the last place of the largest; 4.8e-7 m at
1 m). Pairs Warp keeps are untouched.

Faces at exactly zero clearance are left as Warp has them (no contact): C,
in float64, keeps some and drops others. The button-press button between its
housing boxes: C 4.1 one contact a box at depth 0, Warp none. stick-push's
thermos cap on the table: C none. A first version kept pairs within the
rounding of zero too: it gave the button C's contacts (button-press-topdown
one-step reward gap max 1.4e-2 -> 6.5e-3) but invented the thermos contact
(stick-push reset gap 1.6e-7 -> 1.1e-3, one-step hand gap 1.3e-5 -> 4.4e-3).

This rebuilds MuJoCo Warp's CCD kernel builder (collision_convex,
ccd_kernel_builder) from its own source, with insertions checked to match
exactly once. Applied only on the MuJoCo release it was checked on
(CHECKED_RELEASES), before Warp has built a convex kernel in the process;
remove it once MuJoCo Warp's GJK resolves these. Derived from the 3.10 flush
patch (branch fix/flush-contacts, 02119f2), re-anchored on 4.1.
"""

from __future__ import annotations

import inspect
import linecache
import warnings

import mujoco
import numpy as np
import warp as wp
from mujoco.mjx.third_party.mujoco_warp._src import (
    collision_convex,
    collision_gjk,
    warp_util,
)
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType

#: MuJoCo releases (major, minor) whose Warp CCD kernel builder was read and
#: patched, and the result checked against C (tests/test_warp_flush.py).
CHECKED_RELEASES = ((4, 1),)
#: How much each pair grows for the search, metres, far below any geom
#: (Meta-World's smallest are millimetres). Inflation adds the skin to the
#: distance exactly, so its size does not change the depth kept. With 1e-5,
#: float32 GJK on the grown shapes still stalled 1-2.5e-6 m short of the
#: origin on flush faces (3 of 9 button poses); 3e-5 and 1e-4 got past it.
FLUSH_SKIN = 1e-4
#: float32 units in the last place, of the contact's largest world
#: coordinate, by which a pair must overlap to be kept.
FLUSH_ULPS = 4.0
#: EPA's tolerance on the skinned geoms, metres: opt.ccd_tolerance (1e-6) is
#: wider than the rounding this rule resolves.
FLUSH_EPA_TOLERANCE = 1e-8
FLOAT32_EPS = float(np.finfo(np.float32).eps)


def skinned_pair(geomtype1: int, geomtype2: int) -> bool:
    """Whether the pair has a curved geom: not a box or mesh on a box or mesh."""
    polytopes = (GeomType.BOX, GeomType.MESH)
    return not (geomtype1 in polytopes and geomtype2 in polytopes)


@wp.func
def flush_tolerance(w1: wp.vec3, w2: wp.vec3) -> float:
    """float32's rounding of the contact's world coordinates: FLUSH_ULPS ulp
    of the largest coordinate of its two witness points."""
    largest = float(0.0)  # noqa: UP018 (a Warp variable needs its type)
    for i in range(3):
        largest = wp.max(largest, wp.max(wp.abs(w1[i]), wp.abs(w2[i])))
    return FLUSH_ULPS * FLOAT32_EPS * largest


_SKIN_SEARCH = """    if wp.static(skinned):
      if dist >= gap and not is_collision_sensor:
        skin1 = geom1_given
        skin2 = geom2_given
        skin1.margin = margin + FLUSH_SKIN
        skin2.margin = margin + FLUSH_SKIN
        # GJK on the grown shapes themselves: gjk_phase would shrink a margined
        # pair back to its bare shapes, where GJK stalls.
        gjk_result = gjk(
          tolerance, gjk_iterations, skin1, skin2, skin1.pos, skin2.pos,
          geomtype1, geomtype2, cutoff, False,
        )
        skin1.index = gjk_result.index1
        skin2.index = gjk_result.index2
        ncollision = 0
        if not (
          gjk_result.dist > tolerance or gjk_result.dim < 2 or gjk_result.separated
        ):
          if ccdid < 0:
            ccdid = wp.atomic_add(nccd_in, geomgeomid, 1)
          if ccdid >= naccdmax_in:
            wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
            return
          dist, ncollision, w1, w2, multiccd_idx = epa_phase(
            FLUSH_EPA_TOLERANCE, epa_iterations, gjk_result, skin1, skin2,
            geomtype1, geomtype2, epa_vert_in[ccdid], epa_vert_index_in[ccdid],
            epa_face_in[ccdid], epa_pr_in[ccdid], epa_norm2_in[ccdid],
            epa_horizon_in[ccdid], wp.static(bool(warn_overflow & OverflowType.EPA_HORIZON)),
            worldid, overflow_out,
          )
        # The skin off again; kept, as one contact, if it overlaps by more
        # than the rounding.
        dist += FLUSH_SKIN
        rounding = flush_tolerance(w1 + origin, w2 + origin)
        if ncollision > 0 and dist < gap - rounding:
          ncollision = 1
          multiccd_idx = -1
          flushed = True
        else:
          dist = gap  # dropped, as Warp would

"""

# (anchor in ccd_kernel_builder's source, its replacement)
_EDITS = (
    (
        _A1
        := '  """Kernel builder for non-heightfield CCD collisions (no hfield args)."""\n',
        _A1 + "  skinned = skinned_pair(geomtype1, geomtype2)\n",
    ),
    # The geoms as given (origin-shifted), before gjk_phase reshapes them.
    (
        _A2 := "    geom2.pos = geom2.pos - origin\n",
        _A2
        + "    geom1_given = geom1\n    geom2_given = geom2\n    flushed = bool(False)\n",
    ),
    # Where Warp is about to drop the pair: the search again on skinned geoms.
    (
        _A3 := "    if dist >= gap and not is_collision_sensor:\n      return\n",
        _SKIN_SEARCH + _A3,
    ),
    # A kept flush pair is one contact: no polygon from GJK's simplex.
    (
        _A4 := "      if not needs_epa and dist < margin and gjk_result.dim > 0:\n",
        "      if flushed:\n        multiccd_idx = -1\n      el" + _A4[6:],
    ),
)

_applied = False


def _convex_kernel_built() -> bool:
    return any(key[-1] == "ccd_kernel_builder" for key in warp_util._KERNEL_CACHE)


def patch_warp_flush_contacts() -> bool:
    """Gives MuJoCo Warp's convex collider C's shallow curved contacts.
    Returns whether it holds; False, with a warning, on an unchecked MuJoCo
    release or once Warp has built a convex kernel in this process."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in CHECKED_RELEASES:
        warnings.warn(
            f"metaworld-mjx's flush contacts for MuJoCo Warp are off: they were"
            f" checked on MuJoCo 4.1, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    if _convex_kernel_built():
        warnings.warn(
            "metaworld-mjx's flush contacts for MuJoCo Warp are off: Warp built"
            " its convex collider in this process before metaworld_mjx patched it.",
            stacklevel=2,
        )
        return False
    builder = collision_convex.ccd_kernel_builder
    source = inspect.getsource(builder)
    for anchor, replacement in _EDITS:
        if source.count(anchor) != 1:
            raise RuntimeError(f"MuJoCo Warp's CCD kernel builder changed: {anchor!r}")
        source = source.replace(anchor, replacement)
    name = "ccd_kernel_builder_c_flush"  # its own key in Warp's kernel cache
    source = source.replace("def ccd_kernel_builder(", f"def {name}(", 1)
    filename = f"<metaworld_mjx: {collision_convex.__file__}, flush patched>"
    # Warp reads a kernel's source through inspect, which reads linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(vars(collision_convex))
    namespace.update(
        skinned_pair=skinned_pair,
        flush_tolerance=flush_tolerance,
        gjk=collision_gjk.gjk,
        FLUSH_SKIN=FLUSH_SKIN,
        FLUSH_ULPS=FLUSH_ULPS,
        FLUSH_EPA_TOLERANCE=FLUSH_EPA_TOLERANCE,
    )
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 (Warp's own source)
    collision_convex.ccd_kernel_builder = namespace[name]
    _applied = True
    return True

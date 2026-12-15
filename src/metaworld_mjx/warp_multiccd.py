"""C MuJoCo's multi-point search for convex pairs, for MuJoCo Warp.

A deliberate workaround, as gymnasium-mjx's capsule-on-plane patch is. For a
convex pair that its EPA cannot clip to a polygon (a box on a cylinder, a
capsule on a cylinder, a cylinder on a mesh), C MuJoCo 3.10's mjc_Convex
(engine_collision_convex.c) finds one contact, then rotates both geoms by
+-1e-3 rad about the contact's two tangent axes, searches again four times,
and keeps each new point farther than 1e-3 of the smaller bounding radius
from those found, at the first point's depth. MuJoCo Warp has no such search
(its multi-point contacts come from EPA clipping between boxes and meshes
only), so these pairs get one contact where C gets up to five: a gripper's
box pad holds a cylindrical puck 5.5 mm deeper (docs/differences.md).

This rebuilds Warp's CCD kernel builder (collision_convex.ccd_kernel_builder)
from its own source with three insertions, checked to match exactly once,
which run the search after the first contact. The pairs are those for which
C runs it with native CCD on, as Meta-World ships: no sphere or ellipsoid,
and a box or mesh on a box or mesh only when the pair has a margin. Without
one, C clips those to a polygon, as Warp does; with one, C's maxContacts
returns 1 ("single pass not supported for margins") and the search runs,
where Warp's EPA keeps one contact ("multicontact not supported for margin",
collision_gjk.py, epa_phase). A box on a box is C's mjc_BoxBox, never this
search. Applied only on the MuJoCo release it was checked on
(CHECKED_RELEASES), and only before Warp has built a convex kernel in the
process; remove it once MuJoCo Warp follows C.
"""

from __future__ import annotations

import inspect
import linecache
import warnings

import mujoco
import warp as wp
from mujoco.mjx.third_party.mujoco_warp._src import collision_convex, warp_util
from mujoco.mjx.third_party.mujoco_warp._src.collision_core import Geom, write_contact
from mujoco.mjx.third_party.mujoco_warp._src.collision_gjk import epa_phase, gjk_phase
from mujoco.mjx.third_party.mujoco_warp._src.math import make_frame
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType, vec5

#: MuJoCo releases (major, minor) whose Warp CCD kernel builder was read and
#: patched, and the result checked against C MuJoCo (tests/test_warp_multiccd.py).
CHECKED_RELEASES = ((3, 10),)

# C MuJoCo 3.10, mjc_Convex: the perturbation angle and the relative tolerance
# for a new point to count as distinct.
ANGLE = 1e-3
RELATIVE_TOLERANCE = 1e-3

mat53 = wp.types.matrix(shape=(5, 3), dtype=float)


@wp.func
def bounding_radius(geom: Geom, geomtype: int) -> float:
    """C MuJoCo's geom_rbound for the convex types that reach the search."""
    if geomtype == GeomType.BOX:
        return wp.length(geom.size)
    if geomtype == GeomType.CYLINDER:
        return wp.sqrt(geom.size[0] * geom.size[0] + geom.size[1] * geom.size[1])
    if geomtype == GeomType.CAPSULE:
        return geom.size[0] + geom.size[1]
    radius = float(0.0)  # a mesh: its farthest vertex from the geom's frame
    for i in range(geom.vertnum):
        radius = wp.max(radius, wp.length(geom.vert[geom.vertadr + i]))
    return radius


@wp.func
def perturbed_contacts(
    tolerance: float,
    cutoff: float,
    gjk_iterations: int,
    epa_iterations: int,
    geomgeomid: int,
    naccdmax_in: int,
    naconmax_in: int,
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    nccd_in: wp.array[int],
    ccdid: int,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    first_pos: wp.vec3,
    first_frame: wp.mat33,
    first_dist: float,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: wp.vec2,
    solreffriction: wp.vec2,
    solimp: vec5,
    geoms: wp.vec2i,
    pairid: wp.vec2i,
    worldid: int,
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    nacon_out: wp.array[int],
) -> int:
    """C's four perturbed searches after a pair's first contact; writes each
    distinct new contact and returns how many are active."""
    distinct_within = RELATIVE_TOLERANCE * wp.min(
        bounding_radius(geom1, geomtype1), bounding_radius(geom2, geomtype2)
    )
    found = mat53()
    found[0] = first_pos
    nfound = int(1)
    nactive = int(0)
    for trial in range(4):
        # C's order: the first tangent axis, then the second; -angle, +angle.
        axis = first_frame[1 + trial // 2]
        angle = wp.where(trial % 2 == 0, -ANGLE, ANGLE)
        rot = wp.quat_to_matrix(wp.quat_from_axis_angle(axis, angle))
        back = wp.transpose(rot)
        # Geom 1 turns by rot about the first contact, geom 2 by its inverse.
        turned1 = geom1
        turned1.rot = rot @ geom1.rot
        turned1.pos = first_pos + rot @ (geom1.pos - first_pos)
        turned2 = geom2
        turned2.rot = back @ geom2.rot
        turned2.pos = first_pos + back @ (geom2.pos - first_pos)
        needs_epa, dist, ncollision, w1, w2, gjk_result, turned1, turned2 = gjk_phase(
            tolerance, cutoff, gjk_iterations, turned1, turned2,
            geomtype1, geomtype2, turned1.pos, turned2.pos,
        )  # fmt: skip
        if needs_epa:
            if ccdid < 0:
                ccdid = wp.atomic_add(nccd_in, geomgeomid, 1)
            if ccdid >= naccdmax_in:
                wp.printf("CCD overflow - please increase naccdmax to %u\n", ccdid)
                return nactive
            dist, ncollision, w1, w2, _ = epa_phase(
                tolerance, epa_iterations, gjk_result, turned1, turned2,
                geomtype1, geomtype2, epa_vert_in[ccdid], epa_vert_index_in[ccdid],
                epa_face_in[ccdid], epa_pr_in[ccdid], epa_norm2_in[ccdid],
                epa_horizon_in[ccdid],
            )  # fmt: skip
        if ncollision == 0 or dist >= cutoff:
            continue
        pos = 0.5 * (w1 + w2)
        distinct = bool(True)
        for i in range(nfound):
            if wp.length(found[i] - pos) <= distinct_within:
                distinct = False
        if not distinct:
            continue
        found[nfound] = pos
        nfound += 1
        # The new point takes the first point's depth (C: con[ncon].dist =
        # con[0].dist) and its own normal.
        nactive += write_contact(
            naconmax_in, nfound - 1, first_dist, pos, make_frame(w1 - w2),
            margin, gap, condim, friction, solref, solreffriction, solimp,
            geoms, pairid, worldid, contact_dist_out, contact_pos_out,
            contact_frame_out, contact_includemargin_out, contact_friction_out,
            contact_solref_out, contact_solreffriction_out, contact_solimp_out,
            contact_dim_out, contact_geom_out, contact_efc_address_out,
            contact_worldid_out, contact_type_out, contact_geomcollisionid_out,
            nacon_out,
        )  # fmt: skip
    return nactive


def searches_pair(geomtype1: int, geomtype2: int, use_multiccd: bool) -> bool:
    """Whether C MuJoCo 3.10, native CCD on, can run the search for this pair
    (for a box or mesh on a box or mesh, only with a margin: needs_margin)."""
    smooth = (GeomType.SPHERE, GeomType.ELLIPSOID)
    if geomtype1 == GeomType.BOX and geomtype2 == GeomType.BOX:
        return False  # C: mjc_BoxBox
    return use_multiccd and geomtype1 not in smooth and geomtype2 not in smooth


def needs_margin(geomtype1: int, geomtype2: int) -> bool:
    """Whether C searches this pair only when it has a margin (C 3.10,
    engine_collision_convex.c, maxContacts and mjc_Convex)."""
    polytopes = (GeomType.BOX, GeomType.MESH)
    return geomtype1 in polytopes and geomtype2 in polytopes


# (anchor in ccd_kernel_builder's source, text inserted after it)
_INSERTIONS = (
    (
        '  """Kernel builder for non-heightfield CCD collisions (no hfield args)."""\n',
        (
            "  search = searches_pair(geomtype1, geomtype2, use_multiccd)\n"
            "  search_any_margin = not needs_margin(geomtype1, geomtype2)\n"
        ),
    ),
    # The search starts from the geoms as given: gjk_phase reshapes capsules.
    (
        "    geom2.margin = margin\n",
        "    geom1_given = geom1\n    geom2_given = geom2\n",
    ),
    (
        "      nactive += active\n",
        """
    if wp.static(search):
      searched = wp.static(search_any_margin) or margin > 0.0
      if ncollision == 1 and pairid[1] == -1 and searched:
        nactive += perturbed_contacts(
          opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]], cutoff,
          gjk_iterations, epa_iterations, geomgeomid, naccdmax_in, naconmax_in,
          epa_vert_in, epa_vert_index_in, epa_face_in, epa_pr_in, epa_norm2_in,
          epa_horizon_in, nccd_in, ccdid, geom1_given, geom2_given, geomtype1,
          geomtype2, points[0], frame, dist, margin, gap, condim, friction,
          solref, solreffriction, solimp, geoms, pairid, worldid,
          contact_dist_out, contact_pos_out, contact_frame_out,
          contact_includemargin_out, contact_friction_out, contact_solref_out,
          contact_solreffriction_out, contact_solimp_out, contact_dim_out,
          contact_geom_out, contact_efc_address_out, contact_worldid_out,
          contact_type_out, contact_geomcollisionid_out, nacon_out,
        )
""",
    ),
)

_applied = False


def patch_warp_convex_search() -> bool:
    """Gives MuJoCo Warp's convex collider C MuJoCo's multi-point search.
    Returns whether it holds; False, with a warning, on an unchecked MuJoCo
    release or once Warp has built a convex kernel in this process."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in CHECKED_RELEASES:
        warnings.warn(
            f"metaworld-mjx's multi-point contact search for MuJoCo Warp is off: it"
            f" was checked on MuJoCo 3.10, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    original = collision_convex.ccd_kernel_builder
    if any(key[-1] == hash(original.__name__) for key in warp_util._KERNEL_CACHE):
        warnings.warn(
            "metaworld-mjx's multi-point contact search for MuJoCo Warp is off:"
            " Warp built its convex collider in this process before"
            " metaworld_mjx was imported.",
            stacklevel=2,
        )
        return False
    source = inspect.getsource(original)
    for anchor, text in _INSERTIONS:
        if source.count(anchor) != 1:
            raise RuntimeError(f"MuJoCo Warp's CCD kernel builder changed: {anchor!r}")
        source = source.replace(anchor, anchor + text)
    name = "ccd_kernel_builder_c_multiccd"  # its own key in Warp's kernel cache
    source = source.replace("def ccd_kernel_builder(", f"def {name}(", 1)
    filename = f"<metaworld_mjx: {collision_convex.__file__}, patched>"
    # Warp reads a kernel's source through inspect, which reads linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(vars(collision_convex))
    namespace.update(
        searches_pair=searches_pair,
        needs_margin=needs_margin,
        perturbed_contacts=perturbed_contacts,
    )
    exec(compile(source, filename, "exec"), namespace)
    collision_convex.ccd_kernel_builder = namespace[name]
    _applied = True
    return True

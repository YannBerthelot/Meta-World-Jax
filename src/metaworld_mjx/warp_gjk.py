"""C MuJoCo's GJK and EPA start on shallow contacts, for MuJoCo Warp.

A deliberate workaround, as warp_multiccd.py is. C MuJoCo 3.10 asks its GJK
for contacts only, never for a distance: mjc_penetration sets
``config.dist_cutoff = 0`` (engine_collision_convex.c:104). For such a call
C's gjk() and polytope4() (engine_collision_gjk.c, at tag 3.10.0) differ from
MuJoCo Warp's gjk() and _polytope4() (collision_gjk.py) in three ways, which
this patch ports:

- Lines 202 and 265-277: the first time the simplex is a tetrahedron
  (``if (n == 3 && backup_gjk)``), C hands it to gjkIntersect() (lines
  420-476, with signedDistance at 404-417 and gjkIntersectSupport at 396-401).
  That search moves one face of the tetrahedron at a time towards the origin
  and answers 1 (the origin is inside: EPA starts from this tetrahedron), 0
  (a face separates it: no contact) or -1 (neither, the origin on a face's
  plane or the iterations spent: GJK carries on with the iterations left).
  MuJoCo Warp has no such fallback.
- Lines 218 and 226: C stops on the squared norm alone (``x_norm <
  min_norm2``). MuJoCo Warp also stops once the squared norm changes by less
  than the squared tolerance between two iterations (``wp.abs(xnorm_old -
  xnorm) < tol2``). The patch drops that stop, as C has none; no check found
  it to change a contact (the fallback above ends GJK first on overlaps, and
  a capsule-on-cylinder probe gave the same contacts and depths), so it is
  kept for fidelity, not as a cause of the missed contacts.
- Lines 1175-1190: polytope4() gives up on the tetrahedron, for a triangle,
  only when the origin lies on a face's plane, within a squared distance of
  mjMINDIST4 (lines 36-44: 1e-30 in double precision, 1e-17 in single).
  MuJoCo Warp uses MIN_DIST = 1e-10 there, a distance of 10 micrometres, as
  C's single-precision build does for polytope2 and polytope3 only. For a
  shallow contact a face of GJK's tetrahedron lies that close to the origin,
  and the triangle Warp falls back to then fails too: no contact. The patch
  takes C's single-precision 1e-17 (3e-9 m, float32's resolution on
  centimetre geoms); Warp is float32.

Together they give C's contacts for a cylinder on a box 1 to 50 micrometres
deep (tests/test_warp_multiccd.py); each alone does not. The rest of these
functions is left as Warp has it. Warp's EPA and gjk_phase call _polytope4
and gjk by their names in collision_gjk, resolved when Warp builds a kernel,
so this rebinds those names before the first build, to Warp's own functions
rebuilt from their source with the changes above, each anchor checked to
match exactly once. Warp keys compiled kernels by the source of the
functions they call, so neither the patched nor the original kernel is
reused for the other. Applied only on the MuJoCo release it was checked on
(CHECKED_RELEASES); remove it once MuJoCo Warp follows C.

It also backports a MuJoCo Warp fix from MuJoCo 3.13. On a deep overlap
with a sphere or a capsule, gjk_phase (3.10-3.12) restores both geoms'
size and margin from values it set only for spheres and capsules, so the
other geom loses its first size: a cylinder its radius, an ellipsoid its x
axis. GJK then runs against a line or a flattened shape and reports no
contact (a capsule whose axis is 1-5 mm inside a cylinder: no contact in
68 of 150 poses where C finds one). 3.13's gjk_phase restores each geom's
original size and margin (orig_size1, orig_margin1, ...), as C, which only
swaps the support functions back (engine_collision_gjk.c, mjc_ccd), does.

Like warp_multiccd.py, it changes GJK for every MuJoCo Warp model in the
process once an environment of this package is built.
"""

from __future__ import annotations

import inspect
import linecache
import warnings

import mujoco
import warp as wp
from mujoco.mjx.third_party.mujoco_warp._src import (
    collision_convex,
    collision_gjk,
    warp_util,
)
from mujoco.mjx.third_party.mujoco_warp._src.collision_core import Geom
from mujoco.mjx.third_party.mujoco_warp._src.collision_gjk import (
    FLOAT_MAX,
    GJKResult,
    support,
)
from mujoco.mjx.third_party.mujoco_warp._src.types import mat43

#: MuJoCo releases (major, minor) whose Warp gjk and _polytope4 were read and
#: patched, and the result checked against C MuJoCo (tests/test_warp_multiccd.py).
CHECKED_RELEASES = ((3, 10),)

# C MuJoCo 3.10, engine_collision_gjk.c:28-29: mjMINVAL2 and mjMAXVAL2.
MINVAL2 = mujoco.mjMINVAL * mujoco.mjMINVAL
MAXVAL2 = mujoco.mjMAXVAL * mujoco.mjMAXVAL
# engine_collision_gjk.c:38, mjMINDIST4 in single precision.
MINDIST4 = 1e-17


@wp.func
def signed_distance(v1: wp.vec3, v2: wp.vec3, v3: wp.vec3):
    """C's signedDistance: the origin's signed distance to a face, and the
    face's normal, unit unless it cannot be recovered."""
    normal = wp.cross(v3 - v1, v2 - v1)
    norm2 = wp.dot(normal, normal)
    if norm2 > MINVAL2 and norm2 < MAXVAL2:
        normal = normal / wp.sqrt(norm2)
        return wp.dot(normal, v1), normal
    return FLOAT_MAX, normal  # C: mjMAX_LIMIT, the face is ignored


@wp.func
def gjk_intersect(
    k: int,
    kmax: int,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    simplex: mat43,
    simplex1: mat43,
    simplex2: mat43,
    simplex_index1: wp.vec4i,
    simplex_index2: wp.vec4i,
):
    """C's gjkIntersect from GJK's tetrahedron at iteration k: 1, with the
    tetrahedron holding the origin, if the geoms overlap; 0 if they do not;
    -1 if it cannot tell. Also returns the iteration it stopped at."""
    result = GJKResult()
    s = wp.vec4i(0, 1, 2, 3)
    while k < kmax:
        d0, n0 = signed_distance(simplex[s[2]], simplex[s[1]], simplex[s[3]])
        d1, n1 = signed_distance(simplex[s[0]], simplex[s[2]], simplex[s[3]])
        d2, n2 = signed_distance(simplex[s[1]], simplex[s[0]], simplex[s[3]])
        d3, n3 = signed_distance(simplex[s[0]], simplex[s[1]], simplex[s[2]])
        # the origin on a face's plane: C gives up, as convergence would fail
        if d3 == 0.0 or d2 == 0.0 or d1 == 0.0 or d0 == 0.0:
            return -1, k, result
        dist = wp.vec4(d0, d1, d2, d3)
        normals = mat43()
        normals[0] = n0
        normals[1] = n1
        normals[2] = n2
        normals[3] = n3
        i = wp.where(dist[0] < dist[1], 0, 1)
        j = wp.where(dist[2] < dist[3], 2, 3)
        index = wp.where(dist[i] < dist[j], i, j)

        if dist[index] > 0.0:  # the origin is inside: EPA starts from here
            tet = mat43()
            tet1 = mat43()
            tet2 = mat43()
            tet_index1 = wp.vec4i()
            tet_index2 = wp.vec4i()
            for v in range(4):
                tet[v] = simplex[s[v]]
                tet1[v] = simplex1[s[v]]
                tet2[v] = simplex2[s[v]]
                tet_index1[v] = simplex_index1[s[v]]
                tet_index2[v] = simplex_index2[s[v]]
            result.simplex = tet
            result.simplex1 = tet1
            result.simplex2 = tet2
            result.simplex_index1 = tet_index1
            result.simplex_index2 = tet_index2
            result.dim = 4
            result.dist = 0.0
            return 1, k, result

        # replace the vertex opposite the face nearest the origin by the
        # support point along that face's normal
        normal = normals[index]
        sp = support(geom1, geomtype1, normal)
        geom1.index = sp.cached_index
        point1 = sp.point
        vertex1 = sp.vertex_index
        sp = support(geom2, geomtype2, -normal)
        geom2.index = sp.cached_index
        v = s[index]
        simplex1[v] = point1
        simplex2[v] = sp.point
        simplex[v] = point1 - sp.point
        simplex_index1[v] = vertex1
        simplex_index2[v] = sp.vertex_index
        if wp.dot(normal, simplex[v]) < 0.0:  # a face separates the origin
            return 0, k, result

        # swap two vertices to keep the tetrahedron's orientation
        i = (index + 1) & 3
        j = (index + 2) & 3
        swap = s[i]
        s[i] = s[j]
        s[j] = swap
        k += 1
    return -1, k, result


# (anchor in Warp's gjk source, its replacement)
_GJK = (
    # C counts GJK's and gjkIntersect's iterations together (k).
    (
        "  for _ in range(gjk_iterations):\n",
        # C: !get_dist, since mjc_penetration passes dist_cutoff 0. Warp passes
        # cutoff = gap (NEW_GAP_SEMANTICS on 3.10): with Meta-World's zero gap
        # this is C's rule.
        "  backup_gjk = cutoff == 0.0\n"
        "  k = int(0)\n"
        "  while k < gjk_iterations:\n",
    ),
    (
        "    if xnorm < tol2 or wp.abs(xnorm_old - xnorm) < tol2:\n",
        "    if xnorm < tol2:\n",
    ),
    # xnorm_old fed only that stop.
    ("  xnorm_old = FLOAT_MAX\n", ""),
    ("    xnorm_old = xnorm\n", ""),
    (
        "    # run the distance subalgorithm to compute the barycentric coordinates\n",
        """    if backup_gjk and n == 3:
      backup_gjk = False
      intersect, k, intersection = gjk_intersect(
        k, gjk_iterations, geom1, geom2, geomtype1, geomtype2,
        simplex, simplex1, simplex2, simplex_index1, simplex_index2,
      )
      if intersect == 1:
        return intersection
      if intersect == 0:
        result = GJKResult()
        result.dim = 0
        result.dist = FLOAT_MAX
        return result

    # run the distance subalgorithm to compute the barycentric coordinates
""",
    ),
    (
        "    if n == 4:\n      break\n",
        "    if n == 4:\n      break\n\n    k += 1\n",
    ),
)

# The same in _polytope4, for its four faces.
_POLYTOPE4 = tuple(
    (f"_attach_face(pt, {face}) < MIN_DIST:", f"_attach_face(pt, {face}) < MINDIST4:")
    for face in ("0, 0, 1, 2", "1, 0, 3, 1", "2, 0, 2, 3", "3, 3, 2, 1")
)

_applied = False


# MuJoCo 3.13's gjk_phase: save each geom's size and margin, restore them.
_GJK_PHASE = (
    (
        "  empty = GJKResult()\n",
        "  empty = GJKResult()\n"
        "  orig_size1 = geom1.size\n"
        "  orig_margin1 = geom1.margin\n"
        "  orig_size2 = geom2.size\n"
        "  orig_margin2 = geom2.margin\n",
    ),
    (
        "    geom1.margin = full_margin1 - size1\n"
        "    geom1.size = wp.vec3(size1, geom1.size[1], geom1.size[2])\n"
        "    geom2.margin = full_margin2 - size2\n"
        "    geom2.size = wp.vec3(size2, geom2.size[1], geom2.size[2])\n",
        "    geom1.margin = orig_margin1\n"
        "    geom1.size = orig_size1\n"
        "    geom2.margin = orig_margin2\n"
        "    geom2.size = orig_size2\n",
    ),
)


def _convex_kernel_built() -> bool:
    """Whether Warp built a kernel that calls gjk or EPA in this process: all
    of them come from collision_convex's kernel builders."""
    names = {"ccd_kernel_builder", "ccd_hfield_kernel_builder"}
    names |= {
        getattr(obj, "__name__", name)
        for name, obj in vars(collision_convex).items()
        if name.endswith("kernel_builder")
    }
    built = {hash(name) for name in names}
    return any(key[-1] in built for key in warp_util._KERNEL_CACHE)


def _rebuilt(name: str, replacements: tuple, extra: dict) -> wp.Function:
    """Warp's collision_gjk function ``name`` rebuilt from its source with
    ``replacements``, each anchor found exactly once."""
    source = inspect.getsource(getattr(collision_gjk, name).func)
    for anchor, text in replacements:
        if source.count(anchor) != 1:
            raise RuntimeError(f"MuJoCo Warp's {name} changed: {anchor!r}")
        source = source.replace(anchor, text)
    new_name = f"{name.lstrip('_')}_c_mujoco"  # its own name in Warp's code
    source = source.replace(f"def {name}(", f"def {new_name}(", 1)
    filename = f"<metaworld_mjx: {collision_gjk.__file__}, {name} patched>"
    # Warp reads a function's source through inspect, which reads linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(vars(collision_gjk))
    namespace.update(__name__=__name__, **extra)
    exec(compile(source, filename, "exec"), namespace)
    return namespace[new_name]


def patch_warp_gjk_intersect() -> bool:
    """Gives MuJoCo Warp's GJK and EPA start C MuJoCo's rules on shallow
    contacts. Returns whether it holds; False, with a warning, on an
    unchecked MuJoCo release or once Warp has built a convex kernel in this
    process."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in CHECKED_RELEASES:
        warnings.warn(
            f"metaworld-mjx's GJK fixes for MuJoCo Warp are off: they were"
            f" checked on MuJoCo 3.10, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    if _convex_kernel_built():
        warnings.warn(
            "metaworld-mjx's GJK fixes for MuJoCo Warp are off: Warp built its"
            " convex collider in this process before metaworld_mjx was imported.",
            stacklevel=2,
        )
        return False
    # Both rebuilt before either is rebound: a changed anchor leaves Warp as is.
    gjk = _rebuilt("gjk", _GJK, {"gjk_intersect": gjk_intersect})
    polytope4 = _rebuilt("_polytope4", _POLYTOPE4, {"MINDIST4": MINDIST4})
    collision_gjk.gjk = gjk
    collision_gjk._polytope4 = polytope4
    # Built after gjk is rebound: its namespace copy then calls the new gjk.
    gjk_phase = _rebuilt("gjk_phase", _GJK_PHASE, {})
    _rebind_gjk_phase(gjk_phase)
    _applied = True
    return True


def _rebind_gjk_phase(gjk_phase: wp.Function) -> None:
    """Every module that calls gjk_phase by name resolves it when Warp builds
    a kernel: collision_gjk (ccd), collision_convex (the CCD kernel builders),
    warp_multiccd (its search) and the CCD kernel builder warp_multiccd may
    have rebuilt in a namespace of its own."""
    from metaworld_mjx import warp_multiccd

    collision_gjk.gjk_phase = gjk_phase
    collision_convex.gjk_phase = gjk_phase
    warp_multiccd.gjk_phase = gjk_phase
    builder = collision_convex.ccd_kernel_builder
    getattr(builder, "__wrapped__", builder).__globals__["gjk_phase"] = gjk_phase

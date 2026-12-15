"""Meta-World's contact margins on MuJoCo Warp, where Warp follows C MuJoCo.

A deliberate workaround, as warp_multiccd.py is. Meta-World's gripper pads
and claws are boxes with a 1 mm margin: contact starts 1 mm before they
touch. MuJoCo Warp's put_model (mujoco_warp/_src/io.py, the check after
"check for unsupported margin") refuses a margin on any box-box, box-mesh or
mesh-mesh pair while MULTICCD is on, as Meta-World ships, though for two of
those its colliders do what C MuJoCo 3.10 does:

- a box on a box, with native CCD off (as this package sets): Warp's
  primitive box_box takes the margin (collision_primitive_core.py), as C's
  mjc_BoxBox does (engine_collision_box.c);
- a box or mesh on a box or mesh, through warp_multiccd's search: with a
  margin, C finds one contact and then searches four perturbed poses
  (engine_collision_convex.c, maxContacts: "single pass not supported for
  margins"); Warp's EPA finds the one contact ("multicontact not supported
  for margin") and warp_multiccd adds the search.

This rebuilds put_model from its own source with one insertion, checked to
match exactly once, that skips the refusal for those pairs; it still
refuses a margin on a box-box pair with native CCD on (Warp's convex
collider then takes the pair, where C keeps mjc_BoxBox). It also needs
warp_gjk: a margin rounds the geoms GJK sees, and on those MuJoCo Warp's own
GJK misplaces some contacts within the margin (without warp_gjk, a pad on
a cylinder 7 mm too deep in tests/test_warp_margins.py; push-v3's puck 7 cm
off after one step from one of Meta-World's states). Applied only on
the MuJoCo release it was checked on (warp_multiccd.CHECKED_RELEASES), and
only with warp_multiccd and warp_gjk in place; remove it once MuJoCo Warp
follows C.
"""

from __future__ import annotations

import inspect
import linecache
import warnings

import mujoco
from mujoco.mjx.third_party import mujoco_warp
from mujoco.mjx.third_party.mujoco_warp._src import io

from metaworld_mjx.warp_gjk import patch_warp_gjk_intersect
from metaworld_mjx.warp_multiccd import CHECKED_RELEASES, patch_warp_convex_search

_ANCHOR = "    def _check_margin(name, t1, t2, margin):\n"
_INSERTION = "      if margin_follows_c(t1, t2, nativeccd_disabled):\n        return\n"


def margin_follows_c(geomtype1: int, geomtype2: int, nativeccd_disabled: int) -> bool:
    """Whether patched MuJoCo Warp treats this pair's margin as C MuJoCo 3.10
    does (with warp_multiccd's search in place)."""
    box = int(mujoco.mjtGeom.mjGEOM_BOX)
    if geomtype1 == box and geomtype2 == box:
        return bool(nativeccd_disabled)  # the primitive collider, as C's
    return True  # a box or mesh on a mesh: one contact, then C's search


_applied = False


def patch_warp_margin_check() -> bool:
    """Lets MuJoCo Warp take margins on the pairs where it follows C MuJoCo.
    Returns whether it holds; False, with a warning, on an unchecked MuJoCo
    release or without warp_multiccd's search and warp_gjk's fixes."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in CHECKED_RELEASES:
        warnings.warn(
            f"metaworld-mjx zeroes Meta-World's contact margins: its margin patch"
            f" for MuJoCo Warp was checked on MuJoCo 3.10, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    if not (patch_warp_convex_search() and patch_warp_gjk_intersect()):
        warnings.warn(
            "metaworld-mjx zeroes Meta-World's contact margins: they need its"
            " multi-point contact search and GJK fixes for MuJoCo Warp, which"
            " are off.",
            stacklevel=2,
        )
        return False
    source = inspect.getsource(io.put_model)
    if source.count(_ANCHOR) != 1:
        raise RuntimeError(f"MuJoCo Warp's put_model changed: {_ANCHOR!r}")
    source = source.replace(_ANCHOR, _ANCHOR + _INSERTION)
    filename = f"<metaworld_mjx: {io.__file__}, patched>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(vars(io))
    namespace["margin_follows_c"] = margin_follows_c
    exec(compile(source, filename, "exec"), namespace)
    # MJX calls mujoco_warp.put_model, imported from io by name.
    io.put_model = mujoco_warp.put_model = namespace["put_model"]
    _applied = True
    return True

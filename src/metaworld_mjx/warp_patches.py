"""This package's patches to MuJoCo Warp, applied in one place.

The environments apply them when they are built, and the tools that compare
MuJoCo Warp with C MuJoCo stage by stage (tools/stage_diff.py) call the same
function, so that they check the Warp the environments run.
"""

from __future__ import annotations


def apply_warp_patches() -> dict[str, bool]:
    """Applies this package's patches to MuJoCo Warp, before Warp builds the
    kernels they change (docs/differences.md): C MuJoCo's multi-point search
    for convex pairs, its GJK on shallow contacts and its box-box contacts.
    Returns whether each holds."""
    from metaworld_mjx.warp_boxbox import patch_warp_box_box
    from metaworld_mjx.warp_gjk import patch_warp_gjk_intersect
    from metaworld_mjx.warp_multiccd import patch_warp_convex_search

    return {
        "convex_search": patch_warp_convex_search(),
        "gjk": patch_warp_gjk_intersect(),
        "box_box": patch_warp_box_box(),
    }

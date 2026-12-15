"""This package's patches to MuJoCo Warp, applied in one place.

The environments apply them when they are built, and the tools that compare
MuJoCo Warp with C MuJoCo stage by stage (tools/stage_diff.py) call the same
function, so that they check the Warp the environments run.
"""

from __future__ import annotations


def apply_warp_patches() -> dict[str, bool]:
    """Applies this package's patches to MuJoCo Warp, before Warp builds the
    kernels they change (docs/differences.md): C MuJoCo's multi-point search
    for convex pairs, its GJK on shallow contacts, its pruning of a clipped
    edge, its contacts between flush faces, its box-box contacts, Meta-World's
    contact margins where Warp then treats them as C does, and C's reference
    acceleration on weld rows.
    Returns whether each holds; where "margins" does not, Meta-World's
    margins must be zeroed (MuJoCo Warp's put_model refuses them)."""
    from metaworld_mjx.warp_boxbox import patch_warp_box_box
    from metaworld_mjx.warp_clip import patch_warp_edge_clip
    from metaworld_mjx.warp_flush import patch_warp_flush_contacts
    from metaworld_mjx.warp_gjk import patch_warp_gjk_intersect
    from metaworld_mjx.warp_margins import patch_warp_margin_check
    from metaworld_mjx.warp_multiccd import patch_warp_convex_search
    from metaworld_mjx.warp_weld import patch_warp_weld_jdotv

    return {
        "convex_search": patch_warp_convex_search(),
        "gjk": patch_warp_gjk_intersect(),
        "edge_clip": patch_warp_edge_clip(),
        # after convex_search and gjk: it rebuilds the CCD builder they patch
        "flush": patch_warp_flush_contacts(),
        "box_box": patch_warp_box_box(),
        "margins": patch_warp_margin_check(),
        "weld": patch_warp_weld_jdotv(),
    }

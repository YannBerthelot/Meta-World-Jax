"""This package's patches to MuJoCo Warp, applied in one place.

The environments apply them when they are built, and the tools that compare
MuJoCo Warp with C MuJoCo stage by stage (tools/stage_diff.py) call the same
function, so that they check the Warp the environments run.
"""

from __future__ import annotations


def apply_warp_patches() -> dict[str, bool]:
    """Applies this package's patches to MuJoCo Warp, before Warp builds the
    kernels they change (docs/differences.md): contacts between flush or
    barely overlapping faces, which float32 GJK drops and C keeps. Returns
    whether each holds."""
    from metaworld_mjx.warp_flush import patch_warp_flush_contacts

    return {"flush": patch_warp_flush_contacts()}

"""This package's patches to MuJoCo Warp, applied in one place.

The environments apply them when they are built, and the tools that compare
MuJoCo Warp with C MuJoCo stage by stage (tools/stage_diff.py) call the same
function, so that they check the Warp the environments run.
"""

from __future__ import annotations


def apply_warp_patches() -> dict[str, bool]:
    """Applies this package's patches to MuJoCo Warp, before Warp builds the
    kernels they change (docs/differences.md). Returns whether each holds;
    none on MuJoCo 4.1, whose Warp follows C where the 3.10 patches did."""
    return {}

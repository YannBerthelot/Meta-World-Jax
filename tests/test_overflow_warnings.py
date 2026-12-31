"""The environments' MuJoCo Warp model prints overflows, but not the solver's
iteration limit.

Contract: the port runs 6 solver iterations on purpose, so Warp 4.1's "solver
iterations limit reached" print (6 times in push-v3's reset and first 5
steps) is off; the overflows that mean lost physics (contacts, constraint
rows, CCD, broadphase) still print, and still raise where the port checks them.
"""

from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType

from metaworld_mjx import make


def test_only_the_solver_iteration_warning_is_off():
    """Bugs caught: the iteration print left on (a line on most steps), or
    every overflow warning switched off with it (warn_overflow = 0)."""
    warn = make("push-v3")._mjx_model.opt._impl.warn_overflow
    assert not warn & OverflowType.ITERATIONS
    kept = (
        OverflowType.NEFC
        | OverflowType.NARROWPHASE
        | OverflowType.BROADPHASE
        | OverflowType.CCD
    )
    assert warn & kept == kept

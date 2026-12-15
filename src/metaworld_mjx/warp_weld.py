"""C MuJoCo 3.10's reference acceleration on weld rows, for MuJoCo Warp.

A deliberate workaround, as warp_multiccd.py is. Since commit 412cee205
("Add Jdot correction for connect and weld constraints"), C MuJoCo 3.10
subtracts Jdot v from the reference acceleration (efc_aref) of connect and
weld rows: mj_referenceConstraint calls mj_Jdotv (engine_core_constraint.c at
tag 3.10.0, lines 1056-1254 and 3131-3148) in mj_fwdVelocity, after
mj_comVel has set the bodies' velocities (cvel) and cdof_dot. MuJoCo Warp
3.10 computes the same correction in make_constraint (constraint.py) and
departs from C twice; Meta-World's hand follows its mocap through a weld, so
every task has the rows:

1. Order. make_constraint runs in fwd_position, before fwd_velocity's
   com_vel (forward.py), so it reads cvel and cdof_dot from the previous
   forward: in a step, the previous substep's state. The translational rows'
   Jdot v and the rotational rows' angular velocities lag by one substep. The
   patch runs com_vel just before make_constraint in fwd_position: com_vel
   reads only qvel and com_pos's cdof, so it gives the values C has, and
   fwd_velocity computes the same again. MuJoCo Warp keeps its order up to
   MuJoCo 4.0.0.
2. The rotational rows (_equality_weld). C differentiates conj(q1) as
   conj(dq1/dt) (mju_negQuat is the conjugate, engine_util_spatial.c:57-62);
   Warp negates all four components of dq1/dt, flipping its scalar part, so
   the first of the product rule's three terms is wrong whenever the second
   body turns. MuJoCo 3.12's Warp takes the conjugate (math.quat_inv); the
   patch backports that.

Both are rebuilt from Warp's own source, each anchor checked to match as
often as expected, and rebound by name: make_constraint launches the weld
kernel by its module-level name, and forward, step1 and inverse call
fwd_position by theirs, resolved at each call. Warp calls made before the
patch (a CUDA graph already captured) keep Warp's rows. Applied only on the
MuJoCo release it was checked on (CHECKED_RELEASES); remove it once MuJoCo
Warp follows C.
"""

from __future__ import annotations

import inspect
import linecache
import warnings

import mujoco
import warp as wp
from mujoco.mjx.third_party import mujoco_warp
from mujoco.mjx.third_party.mujoco_warp._src import constraint, forward

#: MuJoCo releases (major, minor) whose C mj_Jdotv and Warp make_constraint
#: were read and the result checked against C (tests/test_warp_weld.py).
CHECKED_RELEASES = ((3, 10),)

# The rebuilt kernel lives in this module, compiled as Warp's constraint module is.
wp.set_module_options({"enable_backward": False})

_WELD_EDITS = (  # (anchor, replacement, occurrences): the site and body branches
    (
        "negqdot1 = wp.quat(-qdot1[0], -qdot1[1], -qdot1[2], -qdot1[3])",
        "negqdot1 = math.quat_inv(qdot1)",
        2,
    ),
)
_ORDER_EDITS = (
    (
        "  constraint.make_constraint(m, d)\n",
        (
            "  smooth.com_vel(m, d)  # metaworld_mjx: C's velocities, before Jdot v\n"
            "  constraint.make_constraint(m, d)\n"
        ),
        1,
    ),
)

_applied = False


def _rebuilt(module, function, name: str, edits, namespace_name: str):
    """``function`` of Warp's ``module`` rebuilt from its source with
    ``edits`` under ``name``, each anchor found as often as expected."""
    function = getattr(function, "func", function)  # a kernel's Python function
    source = inspect.getsource(function)
    for anchor, replacement, count in edits:
        if source.count(anchor) != count:
            raise RuntimeError(f"MuJoCo Warp's {function.__name__} changed: {anchor!r}")
        source = source.replace(anchor, replacement)
    source = source.replace(f"def {function.__name__}(", f"def {name}(", 1)
    filename = f"<metaworld_mjx: {module.__file__}, {name}>"
    # Warp reads a kernel's source through inspect, which reads linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(vars(module), __name__=namespace_name)
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 (Warp's own source)
    return namespace[name]


def patch_warp_weld_jdotv() -> bool:
    """Gives MuJoCo Warp's connect and weld rows C MuJoCo 3.10's reference
    acceleration. Returns whether it holds; False, with a warning, on an
    unchecked MuJoCo release."""
    global _applied
    if _applied:
        return True
    version = mujoco.mj_version()
    if (version // 1_000_000, version // 1_000 % 1_000) not in CHECKED_RELEASES:
        warnings.warn(
            f"metaworld-mjx's weld fix for MuJoCo Warp is off: it was checked"
            f" on MuJoCo 3.10, not {mujoco.__version__}.",
            stacklevel=2,
        )
        return False
    # Both rebuilt before either is rebound: a changed anchor leaves Warp as is.
    weld = _rebuilt(
        constraint,
        constraint._equality_weld,
        "_equality_weld_c310",
        _WELD_EDITS,
        __name__,
    )
    fwd_position = _rebuilt(
        forward, forward.fwd_position, "fwd_position", _ORDER_EDITS, forward.__name__
    )
    constraint._equality_weld = weld
    forward.fwd_position = fwd_position
    mujoco_warp.fwd_position = fwd_position
    _applied = True
    return True

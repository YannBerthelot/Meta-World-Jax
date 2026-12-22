"""Physics stage by stage, C MuJoCo against MuJoCo Warp, from the same state.

Meta-World's scripted expert runs fully observable from frozen reset vectors.
Every --every steps, before one of the step's substeps (in turn), its state
(STATE_FIELDS) starts MuJoCo's pipeline, run one stage at a time (STAGES,
kinematics to the Euler step) by C MuJoCo on Meta-World's model, by C MuJoCo
on this package's model (as the environments load it: 6 solver iterations,
margins zeroed only where Warp's patches do not hold) and by MuJoCo Warp, with
this package's patches (warp_patches), on this package's model. C's models
have their real numbers rounded to float32 and the state is rounded too, so
both sides start from Warp's numbers.
After each stage the MjData fields the stage writes are compared three ways:

- metaworld: Warp against C on Meta-World's model (the oracle), both run
  through the pipeline from the state;
- same-model: the same against C on this package's model, so a departure
  here and not in metaworld is the model change;
- isolated: each Warp stage from C's data just before it (same model): the
  stage's own departure, not one carried from an earlier stage.

Contacts are matched as sets, by geom pair then by position (never by
index); constraint rows by their contact, equality, joint or dof and their
place in it, a contact's friction rows in one tangent basis. Accelerations
and velocities are compared in the inertia's units (_inertial), the solver's
qacc by Newton's objective.

Tolerance: C runs again from the state moved by 2**-20 (8 float32 roundings)
in a random direction; that change is each value's floor, and a difference
departs above FLOOR_FACTOR times the floor plus RELATIVE times the value's
scale (contacts: plus CONTACT_ABSOLUTE). A contact or row that C itself gains
or loses under the move never departs. Per task and comparison: how often
each stage is the first to depart, how often each departs, the first
departures by quantity and object, and each stage's largest departure.
Counts by quantity, object and contact class are lower bounds: a stage gives
one departure per state (a contact count first, else its worst value), and
the summary keeps the 8 commonest first departures and 12 contact classes.

    python tools/stage_diff.py --task push-v3 --episodes 3 --steps 500 \
        --every 5 --out stage-diff.jsonl
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import json
import os
import time
from collections.abc import Callable

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # only for _environment(); no JAX here

import mujoco
import numpy as np
from scipy.optimize import linear_sum_assignment

STATE_FIELDS = (
    "qpos",
    "qvel",
    "act",
    "ctrl",
    "mocap_pos",
    "mocap_quat",
    "qacc_warmstart",
    "qfrc_applied",
    "xfrc_applied",
)
# Read by Warp's make_constraint (the Jdot v of weld and connect rows). Warp
# 4.1's fwd_position computes them first when such rows exist
# (forward.needs_eq_com_vel), as C does; carried in from C's state all the same.
LAGGED_FIELDS = ("cvel", "cdof_dot")
# The floor's move: 2**-20 relative is 8 roundings of float32 (eps 2**-23).
PERTURBATION = 2.0**-20
# A difference ten times C's own change under that move is not rounding.
FLOOR_FACTOR = 10.0
# 1e-5 of a field's largest value: 84 float32 roundings, for the fields whose
# floor is zero (model constants, inputs the move does not reach).
RELATIVE = 1e-5
# Contacts: 10 um in position and depth (ten times C's and Warp's 1e-6 CCD
# tolerance, 100 roundings at 1 m) and 1e-4 in the unit normal.
CONTACT_ABSOLUTE = {"contact.pos": 1e-5, "contact.dist": 1e-5, "contact.normal": 1e-4}
CONTACT_PARAMS = ("includemargin", "friction", "solref", "solimp", "dim")
# C MuJoCo 4.1's mjContact fields (3.10's H went; adhesion and surfacevel came).
CONTACT_FIELDS = (
    "adhesion",
    "dim",
    "dist",
    "efc_address",
    "elem",
    "exclude",
    "flex",
    "frame",
    "friction",
    "geom",
    "geom1",
    "geom2",
    "includemargin",
    "mu",
    "pos",
    "solimp",
    "solref",
    "solreffriction",
    "surfacevel",
    "vert",
)
# A row is never judged finer than 1e-2 of its field's largest scale, so
# RELATIVE of that (1e-7): float32's resolution when rows share operands.
FIELD_RESOLUTION = 1e-2
CONTACT_TYPES = (
    mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC,
)
# Which object a field's first axis indexes, to name the worst element.
FIELD_OBJECT = {
    **dict.fromkeys(
        ("xpos", "xmat", "xipos", "ximat", "subtree_com", "cinert", "crb", "cvel"),
        "body",
    ),
    **dict.fromkeys(("xanchor", "xaxis"), "joint"),
    **dict.fromkeys(("geom_xpos", "geom_xmat"), "geom"),
    **dict.fromkeys(("site_xpos", "site_xmat"), "site"),
    **dict.fromkeys(
        ("actuator_length", "actuator_velocity", "actuator_force"), "actuator"
    ),
    "qpos": "qpos",
    "M": "M",
    "actuator_moment": "moment",
}


@dataclasses.dataclass(frozen=True)
class Stage:
    name: str
    c: tuple[Callable, ...]
    warp: Callable  # (W, model, data), W the namespace of MuJoCo Warp's modules
    fields: tuple[str, ...] = ()
    rows: tuple[str, ...] = ()
    contacts: bool = False
    # Warp workspace an earlier Warp stage fills and C's data lacks, for the
    # isolated run (put_data copies C's MjData only).
    prepare: Callable | None = None


def _islands(W, m, d):
    if m.ntree > 1 and not (m.opt.disableflags & W.types.DisableBit.ISLAND):
        W.island.island(m, d)


def _make_constraint(W, m, d):
    if W.forward.needs_eq_com_vel(m):  # Warp 4.1's fwd_position: velocities first
        W.smooth.com_vel(m, d)
    W.constraint.make_constraint(m, d)
    _islands(W, m, d)


def _before_solver(W, m, d):
    """Warp's islands and factorisation, as its pipeline has them before its
    solver (put_data copies C's island count and LDL diagonal instead)."""
    _islands(W, m, d)
    W.forward.fwd_acceleration(m, d, factorize=True)


def _warp_calls(*names):
    def run(W, m, d):
        for name in names:
            module, function = name.split(".")
            getattr(getattr(W, module), function)(m, d)

    return run


# C MuJoCo 3.10's mj_step (mj_fwdPosition, mj_fwdVelocity, ..., mj_Euler) and
# MuJoCo Warp's step (forward.py: fwd_position with factorize=False, ...), in
# their own order, split where both can be compared.
STAGES = (
    Stage(
        "kinematics",
        (mujoco.mj_kinematics,),
        _warp_calls("smooth.kinematics"),
        (
            "xpos",
            "xmat",
            "xipos",
            "ximat",
            "xanchor",
            "xaxis",
            "geom_xpos",
            "geom_xmat",
            "site_xpos",
            "site_xmat",
        ),
    ),
    Stage(
        "com_pos",
        (mujoco.mj_comPos, mujoco.mj_camlight, mujoco.mj_flex, mujoco.mj_tendon),
        _warp_calls(
            "smooth.com_pos", "smooth.camlight", "smooth.flex", "smooth.tendon"
        ),
        ("subtree_com", "cinert", "cdof"),
    ),
    Stage(
        "inertia",
        (mujoco.mj_makeM, mujoco.mj_factorM),
        _warp_calls("smooth.crb", "smooth.tendon_armature"),
        ("crb", "M"),
    ),
    Stage(
        "collision",
        (mujoco.mj_collision,),
        _warp_calls("collision_driver.collision"),
        contacts=True,
    ),
    Stage(
        "constraint",
        (mujoco.mj_makeConstraint, mujoco.mj_island, mujoco.mj_projectConstraint),
        _make_constraint,
        rows=("J", "pos", "margin", "D", "frictionloss"),
    ),
    Stage(
        "transmission",
        (mujoco.mj_transmission,),
        _warp_calls("smooth.transmission"),
        ("actuator_length", "actuator_moment"),
    ),
    Stage(
        "velocity",
        (mujoco.mj_fwdVelocity,),
        _warp_calls("forward.fwd_velocity"),
        ("actuator_velocity", "cvel", "cdof_dot", "qfrc_bias", "qfrc_passive"),
        # Rows' velocity and reference acceleration: C's mj_referenceConstraint
        # here, after mj_comVel (its weld and connect rows subtract Jdot v);
        # Warp's make_constraint, with the cvel and cdof_dot its data holds
        # (the state's own, as Warp 4.1's fwd_position: _make_constraint).
        rows=("vel", "aref"),
        prepare=_make_constraint,
    ),
    Stage(
        "actuation",
        (mujoco.mj_fwdActuation,),
        _warp_calls("forward.fwd_actuation"),
        ("actuator_force", "qfrc_actuator"),
    ),
    Stage(
        "acceleration",
        (mujoco.mj_fwdAcceleration,),
        lambda W, m, d: W.forward.fwd_acceleration(m, d, factorize=True),
        ("qfrc_smooth", "qacc_smooth"),
    ),
    # The solver by Newton's objective at its qacc (_inertial). Not row by row:
    # C's solver per island copies efc_force back but leaves efc_state stale.
    Stage(
        "solver",
        (mujoco.mj_fwdConstraint,),
        _warp_calls("solver.solve"),
        ("qacc",),
        prepare=_before_solver,
    ),
    # Warp's Euler step solves (M + h D) qacc' = M qacc with M qacc from its
    # solver's workspace (efc.Ma), as C's mj_Euler with mj_mulM.
    Stage(
        "integrate",
        (mujoco.mj_Euler,),
        _warp_calls("forward.euler"),
        ("qpos", "qvel"),
        prepare=lambda W, m, d: W.support.mul_m(m, d, d.efc.Ma, d.qacc),
    ),
)


def warp_modules(device: str = "cpu"):
    """MuJoCo Warp's modules on ``device``, with this package's patches
    applied first by the environments' own call (``patches``: which hold)."""
    from metaworld_mjx.warp_patches import apply_warp_patches

    patches = apply_warp_patches()
    import warp as wp
    from mujoco.mjx.third_party.mujoco_warp._src import (
        collision_driver,
        constraint,
        forward,
        io,
        island,
        smooth,
        solver,
        support,
        types,
    )

    wp.config.quiet = True
    wp.set_device(device)
    return argparse.Namespace(
        collision_driver=collision_driver,
        constraint=constraint,
        forward=forward,
        io=io,
        island=island,
        smooth=smooth,
        solver=solver,
        support=support,
        types=types,
        patches=patches,
    )


# -- naming -------------------------------------------------------------------


def _name(model, kind: str, i: int) -> str:
    obj = {
        "body": mujoco.mjtObj.mjOBJ_BODY,
        "joint": mujoco.mjtObj.mjOBJ_JOINT,
        "geom": mujoco.mjtObj.mjOBJ_GEOM,
        "site": mujoco.mjtObj.mjOBJ_SITE,
        "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR,
    }
    if kind == "dof":
        return f"{_name(model, 'joint', int(model.dof_jntid[i]))}/dof{i}"
    if kind == "qpos":
        joint = int(np.searchsorted(model.jnt_qposadr, i, side="right") - 1)
        return f"{_name(model, 'joint', joint)}/qpos{i}"
    if kind == "M":
        row = int(np.searchsorted(model.M_rowadr, i, side="right") - 1)
        return f"M[{_name(model, 'dof', row)},{_name(model, 'dof', int(model.M_colind[i]))}]"
    name = mujoco.mj_id2name(model, obj[kind], i)
    if kind == "geom" and not name:
        return f"geom{i}@{_name(model, 'body', int(model.geom_bodyid[i]))}"
    return name or f"{kind}{i}"


def _pair_name(model, pair) -> str:
    return "/".join(_name(model, "geom", g) for g in pair)


# -- matching -----------------------------------------------------------------


def _pairs(d) -> dict[tuple[int, int], list[int]]:
    """Active contacts by geom pair. C also lists contacts it excludes
    (contact.exclude: in a gap, between fused or fixed bodies), with no rows;
    Warp writes active contacts only."""
    out = collections.defaultdict(list)
    for i in range(d.ncon):
        if d.contact.exclude[i] == 0:
            out[tuple(sorted(int(g) for g in d.contact.geom[i]))].append(i)
    return out


def _drop_excluded(d) -> None:
    """Keeps only C's active contacts in ``d``, as Warp would hold them, and
    renumbers the contact rows' efc_id (Warp's solver reads each row's
    contact, for its friction, through it)."""
    keep = np.flatnonzero(d.contact.exclude[: d.ncon] == 0)
    for field in CONTACT_FIELDS:
        values = getattr(d.contact, field)
        values[: keep.size] = values[keep]
    renumber = np.full(d.ncon, -1)
    renumber[keep] = np.arange(keep.size)
    rows = np.isin(d.efc_type[: d.nefc], CONTACT_TYPES)
    d.efc_id[: d.nefc][rows] = renumber[d.efc_id[: d.nefc][rows]]
    d.ncon = keep.size


def match_contacts(ref, other):
    """Ref's contact index to other's, matched per geom pair by position, and
    the pairs whose counts differ: {pair: (ref count, other count)}."""
    mine, theirs = _pairs(ref), _pairs(other)
    match, counts = {}, {}
    for pair in mine.keys() | theirs.keys():
        i, j = mine.get(pair, []), theirs.get(pair, [])
        if len(i) != len(j):
            counts[pair] = (len(i), len(j))
        if i and j:
            cost = np.linalg.norm(
                ref.contact.pos[i][:, None] - other.contact.pos[j][None], axis=-1
            )
            rows, cols = linear_sum_assignment(cost)
            match.update({i[a]: j[b] for a, b in zip(rows, cols)})
    return match, counts


def _sign(d, i) -> float:
    """+1 if contact i lists its geoms in increasing order, else -1: the
    normal (geom 1 to geom 2) and friction rows flip with the order."""
    return 1.0 if d.contact.geom[i][0] <= d.contact.geom[i][1] else -1.0


def _row_index(d, contact_key) -> dict[tuple, int]:
    out, seen = {}, collections.Counter()
    for row in range(d.nefc):
        kind, ident = int(d.efc_type[row]), int(d.efc_id[row])
        base = (
            ("contact", contact_key(ident)) if kind in CONTACT_TYPES else (kind, ident)
        )
        out[base + (seen[base],)] = row
        seen[base] += 1
    return out


def match_rows(ref, other, contacts: dict[int, int]):
    """Ref's constraint row to (other's row, weights, ref rows): other's row
    is ``weights @ ref rows`` (a friction row in other's tangent basis, from
    ref's two), or ref's row itself (weights None). Also the row groups whose
    sizes differ: {(type, id): (ref rows, other rows)}."""
    back = {j: i for i, j in contacts.items()}
    mine = _row_index(ref, lambda i: i)
    theirs = _row_index(other, lambda j: back.get(j, ("unmatched", j)))
    rows, counts = {}, collections.defaultdict(lambda: [0, 0])
    for key in mine.keys() - theirs.keys():
        counts[key[:-1]][0] += 1
    for key in theirs.keys() - mine.keys():
        counts[key[:-1]][1] += 1
    for key in mine.keys() & theirs.keys():
        weights, sources = None, (mine[key],)
        if key[0] == "contact" and key[-1] in (1, 2, 4, 5):  # tangent rows
            i, j = key[1], contacts[key[1]]
            t = ref.contact.frame[i].reshape(3, 3)[1:]
            u = other.contact.frame[j].reshape(3, 3)[1:]
            k = (key[-1] - 1) % 3  # 0 or 1: first or second tangent
            weights = _sign(ref, i) * _sign(other, j) * (u @ t.T)[k]
            first = key[:-1] + (key[-1] - k,)
            sources = (mine[first], mine[first[:-1] + (first[-1] + 1,)])
        rows[mine[key]] = (theirs[key], weights, sources, key)
    return rows, {k: tuple(v) for k, v in counts.items()}


# -- comparison ---------------------------------------------------------------


@dataclasses.dataclass
class Quantity:
    gap: np.ndarray  # one per ref element, contact or row; nan where unmatched
    scale: float | np.ndarray
    label: Callable[[int], str]
    power: int = 1  # 2 for a cost, quadratic in the difference


def _mul_m(model, d, vector):
    out = np.zeros(model.nv)
    mujoco.mj_mulM(model, d, out, vector)
    return out


def _cost(model, d, qacc) -> float:
    """C's Newton objective at ``qacc`` in d's problem: Gauss's term,
    (qacc - qacc_smooth)' M (qacc - qacc_smooth) / 2, plus the constraints'."""
    scratch = mujoco.MjData(model)
    mujoco.mj_copyData(scratch, model, d)
    jar = _efc(d, "J", model.nv) @ qacc - d.efc_aref[: d.nefc]
    cost = np.zeros((1, 1))  # MuJoCo 4's binding: jar (nefc, 1), cost (1, 1)
    mujoco.mj_constraintUpdate(model, scratch, jar.reshape(-1, 1), cost)
    return (
        0.5 * (_mul_m(model, d, qacc) - d.qfrc_smooth) @ (qacc - d.qacc_smooth)
        + cost[0, 0]
    )


def _inertial(model, ref, other, field):
    """Accelerations and velocities in the inertia's units, those they are
    solved in, so that a light finger's are not judged on the arm's scale:
    qacc_smooth by its residual M a - f (forces), qvel by M dv (momenta), the
    solver's qacc by how much higher Newton's objective is there than at C's
    (a cost: compared to squared tolerances)."""
    if field == "qacc_smooth":
        gap = np.abs(_mul_m(model, ref, other.qacc_smooth) - ref.qfrc_smooth)
        return gap, float(np.max(np.abs(ref.qfrc_smooth))), 1
    if field == "qvel":
        gap = np.abs(_mul_m(model, ref, other.qvel - ref.qvel))
        return gap, float(np.max(np.abs(_mul_m(model, ref, ref.qvel)))), 1
    best = _cost(model, ref, ref.qacc)
    excess = max(_cost(model, ref, other.qacc) - best, 0.0)
    scale = abs(best) + 0.5 * ref.qacc @ _mul_m(model, ref, ref.qacc)
    return np.array([excess]), float(scale), 2


INERTIAL = {"acceleration": "qacc_smooth", "integrate": "qvel", "solver": "qacc"}


def compare(stage: Stage, model, ref, other):
    """Gaps of ``stage``'s outputs, other against ref, and the contact pairs
    and constraint groups whose counts differ."""
    out, counts = {}, {}
    for field in stage.fields:
        if INERTIAL.get(stage.name) == field:
            gap, scale, power = _inertial(model, ref, other, field)
            label = (
                (lambda k, f=field: f"{f}:{_name(model, 'dof', k)}")
                if gap.size > 1
                else (lambda k: "Newton's objective")
            )
            out[field] = Quantity(gap, scale, label, power)
            continue
        a, b = np.asarray(getattr(ref, field)), np.asarray(getattr(other, field))
        per = max(a.size // max(a.shape[0], 1), 1)
        kind = FIELD_OBJECT.get(field, "dof")

        def label(k, kind=kind, per=per, f=field):
            return f"{f}:{_object(model, ref, kind, k // per)}"

        gap = np.abs(b - a)
        if field == "subtree_com":
            # A massless subtree's centre is C's xipos and Warp's 0, and is
            # used nowhere (its inertia is zero): not compared.
            gap[model.body_subtreemass < mujoco.mjMINVAL] = np.nan
        out[field] = Quantity(gap.ravel(), _scale(a, b), label)
    if stage.contacts or stage.rows:
        contacts, pair_counts = match_contacts(ref, other)
    if stage.contacts:
        counts.update(
            {
                ("contact", _pair_name(model, p)): (*c, _depths(ref, other, p))
                for p, c in pair_counts.items()
            }
        )
        out.update(_contact_gaps(model, ref, other, contacts))
    if stage.rows:
        rows, row_counts = match_rows(ref, other, contacts)
        counts.update(
            {("row", _group_name(model, ref, k)): c for k, c in row_counts.items()}
        )
        out.update(_row_gaps(stage, model, ref, other, rows))
    return out, counts


def _depths(ref, other, pair) -> dict:
    """The pair's contact depths on each side (dist: negative is penetration),
    to tell a margin (C's dist > 0) from a shallow or missed contact."""
    out = {}
    for side, d in (("dist", ref), ("other_dist", other)):
        dist = [float(d.contact.dist[i]) for i in _pairs(d).get(pair, [])]
        out[side] = [min(dist), max(dist)] if dist else []
    return out


def _object(model, d, kind, k):
    if kind == "moment":
        return _name(
            model,
            "actuator",
            int(np.searchsorted(d.moment_rowadr, k, side="right") - 1),
        )
    return _name(model, kind, k)


def _scale(a, b) -> float:
    return float(max(np.max(np.abs(a), initial=0.0), np.max(np.abs(b), initial=0.0)))


def _contact_gaps(model, ref, other, contacts):
    n = ref.ncon
    gaps = {
        q: np.full(n, np.nan)
        for q in (
            "contact.pos",
            "contact.dist",
            "contact.normal",
            *(f"contact.{p}" for p in CONTACT_PARAMS),
        )
    }
    for i, j in contacts.items():
        c, w = ref.contact, other.contact
        gaps["contact.pos"][i] = np.max(np.abs(w.pos[j] - c.pos[i]))
        gaps["contact.dist"][i] = abs(w.dist[j] - c.dist[i])
        gaps["contact.normal"][i] = np.max(
            np.abs(_sign(other, j) * w.frame[j][:3] - _sign(ref, i) * c.frame[i][:3])
        )
        for p in CONTACT_PARAMS:
            gaps[f"contact.{p}"][i] = np.max(
                np.abs(
                    np.asarray(getattr(w, p)[j], float)
                    - np.asarray(getattr(c, p)[i], float)
                )
            )

    def label(i):
        pair = tuple(sorted(int(g) for g in ref.contact.geom[i]))
        return f"{_pair_name(model, pair)}#{_pairs(ref)[pair].index(i)}"

    scale = {
        f"contact.{p}": _scale(
            np.asarray(getattr(ref.contact, p), float),
            np.asarray(getattr(other.contact, p), float),
        )
        for p in CONTACT_PARAMS
    }
    return {q: Quantity(g, scale.get(q, 0.0), label) for q, g in gaps.items()}


def _group_name(model, d, base) -> str:
    if base[0] == "contact":
        ident = base[1]
        if isinstance(ident, tuple):  # unmatched contact of the other side
            return "contact (unmatched)"
        pair = tuple(sorted(int(g) for g in d.contact.geom[ident]))
        return f"contact {_pair_name(model, pair)}"
    kind, ident = base
    what = mujoco.mjtConstraint(kind).name.removeprefix("mjCNSTR_")
    if kind == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
        return f"{what} {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, ident) or ident}"
    if kind == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
        return f"{what} {_name(model, 'joint', ident)}"
    return f"{what} {_name(model, 'dof', ident) if 'DOF' in what else ident}"


def _row_gaps(stage, model, ref, other, rows):
    mine = {f: _efc(ref, f, model.nv) for f in stage.rows}
    theirs = {f: _efc(other, f, model.nv) for f in stage.rows}
    gaps = {f"efc.{f}": np.full(ref.nefc, np.nan) for f in stage.rows}
    for r, (o, weights, sources, _) in rows.items():
        for f in stage.rows:
            expected = mine[f][r]
            if weights is not None and f in ("J", "vel", "aref", "force"):
                expected = weights @ np.stack([mine[f][s] for s in sources])
            gaps[f"efc.{f}"][r] = np.max(np.abs(theirs[f][o] - expected))
    labels = {
        r: f"{_group_name(model, ref, key[:-1])} row {key[-1]}"
        for r, (*_, key) in rows.items()
    }
    scale = {f: _row_scale(model, ref, f) for f in stage.rows}
    return {
        q: Quantity(g, scale[q[4:]], lambda r: labels.get(r, f"row {r}"))
        for q, g in gaps.items()
    }


def _row_scale(model, d, field):
    """Each row on the scale of the terms it is computed from (a weld's rows
    reach 1e3, a friction row's 1): rounding is relative to those, not to
    the result, which may be near zero."""
    n, nv = d.nefc, model.nv
    pos = _efc(d, "pos", nv) - _efc(d, "margin", nv)
    if field in ("pos", "margin"):  # differences of positions: metres, radians
        return np.full(n, np.max(np.abs(pos), initial=0.0))
    if field in ("D", "frictionloss"):
        return _resolved(np.abs(_efc(d, field, nv)))
    J = _efc(d, "J", nv)
    if field == "J":
        return _resolved(np.max(np.abs(J), axis=1, initial=0.0))
    terms = np.abs(J) @ np.abs(d.qvel)  # J qvel
    if field == "vel":
        return _resolved(terms)
    k, b, imp = (d.efc_KBIP[:n, i] for i in range(3))
    damper, spring = b * _efc(d, "vel", nv), k * imp * pos
    rest = _efc(d, "aref", nv) + damper + spring  # C's Jdot v of weld and connect rows
    return _resolved(b * terms + np.abs(spring) + np.abs(rest))


def _resolved(scale):
    return np.maximum(scale, FIELD_RESOLUTION * np.max(scale, initial=0.0))


def _efc(d, field, nv):
    if field == "J":
        return np.asarray(d.efc_J[: d.nefc * nv], float).reshape(d.nefc, nv)
    return np.asarray(getattr(d, f"efc_{field}")[: d.nefc], float)


def judge(stage, model, ref, other, moved):
    """The worst departure of ``other`` from ``ref`` at ``stage`` (None if
    none), with ``moved``, ref's run from the moved state, as the floor."""
    gaps, counts = compare(stage, model, ref, other)
    floors, floor_counts = compare(stage, model, ref, moved)
    worst, worst_ratio = None, 0.0
    for (what, name), (n_ref, n_other, *depths) in counts.items():
        if (
            floor_counts.get((what, name), (n_ref, n_ref))[1] == n_ref
        ):  # C keeps its count
            return {
                "stage": stage.name,
                "quantity": f"{what}.count",
                "object": name,
                "count": [n_ref, n_other],
                **(depths[0] if depths else {}),
            }
    for q, g in gaps.items():
        floor = np.where(np.isnan(floors[q].gap), np.inf, floors[q].gap)
        tol = (
            FLOOR_FACTOR**g.power * floor
            + RELATIVE**g.power * g.scale
            + CONTACT_ABSOLUTE.get(q, 0.0)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(np.isnan(g.gap) | (g.gap == 0), 0.0, g.gap / tol)
        if ratio.size and ratio.max() > max(worst_ratio, 1.0):
            k = int(np.argmax(ratio))
            worst_ratio = float(ratio[k])
            worst = {
                "stage": stage.name,
                "quantity": q,
                "object": g.label(k),
                "gap": float(g.gap[k]),
                "tol": float(tol[k]),
            }
    return worst


# -- runs ---------------------------------------------------------------------


def state_data(model, state):
    """A fresh MjData of ``model`` holding ``state`` (STATE_FIELDS, LAGGED_FIELDS)."""
    d = mujoco.MjData(model)
    for field, value in state.items():
        getattr(d, field)[:] = value
    return d


def stage_diff(models, W, port, warp_model, state, rng, naconmax=2000, njmax=1000):
    """Each comparison's worst departure per stage, from one state.

    ``models``: C's models, {"metaworld": ..., "same-model": ...} (from
    c_model); ``port``: the model ``warp_model`` was put from; ``state``:
    STATE_FIELDS, already rounded to float32."""
    moved = {
        f: v * (1 + PERTURBATION * rng.choice((-1.0, 1.0), np.shape(v)))
        if f in STATE_FIELDS
        else v
        for f, v in state.items()
    }
    runs = {
        name: (m, state_data(m, state), state_data(m, moved))
        for name, m in models.items()
    }
    warp = W.io.put_data(port, state_data(port, state), naconmax=naconmax, njmax=njmax)
    chained, isolated = mujoco.MjData(port), mujoco.MjData(port)
    out = {name: [] for name in (*models, "isolated")}
    for stage in STAGES:
        before = mujoco.MjData(port)
        mujoco.mj_copyData(before, port, runs["same-model"][1])
        for model, d, d_moved in runs.values():
            for call in stage.c:
                call(model, d)
                call(model, d_moved)
        stage.warp(W, warp_model, warp)
        W.io.get_data_into(chained, port, warp)
        chained.contact.exclude[: chained.ncon] = 0  # not written by get_data_into
        for name, (model, d, d_moved) in runs.items():
            out[name].append(judge(stage, model, d, chained, d_moved))
        _drop_excluded(before)
        alone = W.io.put_data(port, before, naconmax=naconmax, njmax=njmax)
        if stage.prepare:
            stage.prepare(W, warp_model, alone)
        stage.warp(W, warp_model, alone)
        W.io.get_data_into(isolated, port, alone)
        isolated.contact.exclude[: isolated.ncon] = 0
        model, d, d_moved = runs["same-model"]
        out["isolated"].append(judge(stage, model, d, isolated, d_moved))
    return out


def c_model(model, native_ccd: bool = True):
    """A copy of ``model`` for C MuJoCo with its real numbers rounded to
    float32, as MuJoCo Warp holds them, so that both sides start from the same
    numbers. With ``native_ccd``, native CCD on (as Meta-World ships it):
    the flag that sends Warp's box-box pairs to its primitive collider sends
    C's convex pairs to libccd instead (C's box-box is always primitive), so
    C keeps its native GJK and EPA, the algorithm Warp's convex collider has."""
    out = copy.copy(model)
    for name in dir(out):
        value = getattr(out, name)
        if (
            isinstance(value, np.ndarray)
            and value.dtype == np.float64
            and value.flags.writeable
        ):
            value[...] = value.astype(np.float32)
    for name in ("timestep", "impratio", "tolerance", "ls_tolerance", "ccd_tolerance"):
        setattr(out.opt, name, float(np.float32(getattr(out.opt, name))))
    out.opt.gravity[:] = out.opt.gravity.astype(np.float32)
    if native_ccd:
        out.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    return out


def port_model(metaworld_model, xml_path):
    """This package's model for Meta-World's, as the environments load it
    (SawyerXYZEnv.__init__ with make()'s defaults: margins kept), with the bodies and sites
    Meta-World's reset moved."""
    from metaworld_mjx import mjx_env
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig, SawyerXYZEnv

    config = SawyerXYZConfig()
    zero_geom_margins = config.zero_geom_margins
    model = mjx_env.load_mj_model(
        str(xml_path),
        timestep=config.sim_dt,
        solver_iterations=config.solver_iterations,
        ls_iterations=config.ls_iterations,
        zero_geom_margins=zero_geom_margins,
    )
    SawyerXYZEnv._reset_mocap_welds(model)
    model.body_pos[:] = metaworld_model.body_pos
    model.site_pos[:] = metaworld_model.site_pos
    return model


def metaworld_states(task, episodes, steps, every, seed):
    """Meta-World's expert, frozen reset vectors: per episode its model and the
    sampled states ({"t", "substep", "state"})."""
    from metaworld import env_dict, policies

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(seed)
    policy = policies.ENV_POLICY_MAP[task]()
    due, samples = [None], []

    def simulate(ctrl, n_frames):  # gymnasium's _step_mujoco_simulation, sampled
        env.data.ctrl[:] = ctrl
        for k in range(n_frames):
            if due[0] == k:
                now = mujoco.MjData(env.model)
                mujoco.mj_copyData(now, env.model, env.data)
                if k == 0:
                    mujoco.mj_fwdPosition(env.model, now)
                    mujoco.mj_fwdVelocity(env.model, now)
                samples.append(
                    {
                        "t": due[1],
                        "substep": k,
                        "state": {
                            f: np.float32(getattr(now, f)).astype(np.float64)
                            for f in STATE_FIELDS + LAGGED_FIELDS
                        },
                    }
                )
            mujoco.mj_step(env.model, env.data)
        mujoco.mj_rnePostConstraint(env.model, env.data)

    for _ in range(episodes):
        env._freeze_rand_vec = False
        env.reset()
        env._freeze_rand_vec = True
        obs, _ = env.reset()
        samples = []
        env._step_mujoco_simulation = simulate
        for t in range(steps):
            due[:] = [len(samples) % env.frame_skip if t % every == 0 else None, t]
            obs, *_ = env.step(policy.get_action(obs))
        del env._step_mujoco_simulation
        yield copy.copy(env.model), samples


def summarise(results):
    """Per comparison: states by first departing stage, the first departures
    by quantity and object (the 8 commonest), and per stage the states it
    departs in (also by the quantity judge reports, one a state: a lower
    bound for any other quantity), its contact count departures by class (the
    12 commonest) and its largest departure."""
    out = {}
    for name in results[0][1]:
        first = collections.Counter()
        stages = {
            s.name: {"departs": 0, "quantities": collections.Counter(), "worst": None}
            for s in STAGES
        }
        objects, missing = collections.Counter(), collections.Counter()
        for where, per_stage in results:
            departures = [d for d in per_stage[name] if d]
            first[departures[0]["stage"] if departures else "none"] += 1
            if departures:
                d = departures[0]
                objects[f"{d['stage']}: {d['quantity']} {d['object']}"] += 1
            for d in departures:
                entry = stages[d["stage"]]
                entry["departs"] += 1
                entry["quantities"][d["quantity"]] += 1
                if d["quantity"] == "contact.count":
                    missing[_count_class(d)] += 1
                if _rank(d) > _rank(entry["worst"]):
                    entry["worst"] = {**d, **where}
        out[name] = {
            "first": dict(first),
            "first_objects": dict(objects.most_common(8)),
            "contact_counts": dict(missing.most_common(12)),
            "stages": stages,
        }
    return out


def _count_class(d) -> str:
    """A contact count departure by pair, by which side has more, and by the
    depth of that side's contacts: within a margin (dist > 0), shallow (all
    within 0.1 mm, as deep as C's 1e-3 rad multi-point perturbation moves a
    5 cm part's rim) or deeper."""
    c_more = d["count"][0] > d["count"][1]
    dist = d["dist"] if c_more else d["other_dist"]
    depth = (
        ("margin" if max(dist) > 0 else "shallow" if min(dist) > -1e-4 else "deep")
        if dist
        else "none"
    )
    return f"{d['object']}: {'C' if c_more else 'Warp'} more, {depth}"


def _rank(d) -> float:
    if d is None:
        return -1.0
    if "count" in d or d["tol"] == 0:  # a count, or a value C gives as exactly 0
        return np.inf
    return d["gap"] / d["tol"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="MuJoCo Warp's device")
    parser.add_argument("--out")
    arguments = parser.parse_args()

    from checkout import committed
    from metaworld_mjx.env_dict import ENV_CLS_MAP
    from same_policy import _environment

    commit = committed()  # before the run: a refusal costs nothing
    W = warp_modules(arguments.device)
    xml = ENV_CLS_MAP[arguments.task].xml_path.fget(None)
    start, results = time.time(), []
    rng = np.random.default_rng(arguments.seed)
    episodes = metaworld_states(
        arguments.task,
        arguments.episodes,
        arguments.steps,
        arguments.every,
        arguments.seed,
    )
    for episode, (mw_model, samples) in enumerate(episodes):
        port = port_model(mw_model, xml)
        warp_model = W.io.put_model(port)
        models = {"metaworld": c_model(mw_model), "same-model": c_model(port)}
        for sample in samples:
            per_stage = stage_diff(models, W, port, warp_model, sample["state"], rng)
            results.append(
                (
                    {
                        "episode": episode,
                        "t": sample["t"],
                        "substep": sample["substep"],
                    },
                    per_stage,
                )
            )
    summary = summarise(results)
    row = {
        "task": arguments.task,
        "commit": commit,
        **_environment(),
        "warp_device": arguments.device,
        "warp_patches": W.patches,
        "states": len(results),
        "episodes": arguments.episodes,
        "steps": arguments.steps,
        "every": arguments.every,
        "seed": arguments.seed,
        "seconds": round(time.time() - start, 1),
        "tolerance": {
            "perturbation": PERTURBATION,
            "floor_factor": FLOOR_FACTOR,
            "relative": RELATIVE,
            **CONTACT_ABSOLUTE,
        },
        "comparisons": summary,
    }
    for name, s in summary.items():
        print(
            f"{arguments.task:26s} {name:10s} first departing stage {s['first']}",
            flush=True,
        )
    if arguments.out:
        with open(arguments.out, "a") as handle:
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

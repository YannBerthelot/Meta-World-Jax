"""Task logic on Meta-World and on metaworld-mjx, from the same physical state.

The physics is the input boundary. C MuJoCo (float64) computes each state's
kinematics, contacts and constraint forces; both sides' task code then reads
the same arrays: Meta-World's observation, ``evaluate_state`` (reward and
info), and the port's ``_get_obs`` and ``compute_reward``, traced in float64
(scoped ``jax.enable_x64``). Both get the same goal and initial values
(Meta-World's, after its reset), so what differs is the task code: a radius,
a tolerance's bounds or margin, the order of the observation, a branch.

States. Meta-World's scripted expert runs --episodes episodes; every --every
steps its state is a base, and from each base a few segments are drawn in
joint space: to the expert's state --every steps later, to the objects'
final (solved) joints, a free object moved onto the goal or by a random
offset, the fingers opened or closed, the arm moved to another base's
joints. Each segment is sampled at --grid points, and every jump of a flag
(success, near_object, grasp_success) or of the reward is located by
bisection on each side; the locations are compared (a radius off by 0.1 mm
moves an edge by 0.1 mm), and both sides are compared again 3 micrometres on
either side of each edge, so every threshold a segment crosses is probed
from both sides.

Resets. --resets N: the port's ``reset`` (MuJoCo Warp) from N of Meta-World's
reset vectors, against Meta-World's goal, initial values and first
observation. --draws N: the port's ``sample_reset_state`` against
Meta-World's own draws (bounds, Kolmogorov-Smirnov per coordinate and on the
object-goal distance), and each port draw given to Meta-World frozen: a
vector Meta-World's rejection loop would redraw is one it never produces.

    python tools/task_trace.py --task pick-place-v3 --out rows.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from checkout import committed
from same_policy import _environment

FLAGS = ("success", "near_object", "grasp_success")
TERMS = ("grasp_reward", "in_place_reward", "obj_to_target")
# Port values go through float32 in places (constants built with as_f32,
# quaternions cast to float32): relative errors of 6e-8. Observations are
# positions of order 1 and unit quaternions; rewards are at most 10 with
# slopes below 1e3 per metre: 1e-5 and 1e-4 sit well above float32 rounding
# and far below any changed radius, bound or margin.
OBS_TOL, VALUE_TOL = 1e-5, 1e-4
# Two edges are the same threshold when within 1 micrometre of each other.
EDGE_TOL = 1e-6
JUMP = 1e-2  # a reward change that survives bisection to 1e-12 is a jump
# Brackets bisected at once, at most, by default. A steep reward slope splits
# into ~ its change / JUMP brackets before they shrink below JUMP; past the
# cap brackets are dropped, counted in each row (brackets_dropped).
MAX_BRACKETS = 1 << 14
# Initial values the port keeps in info, under Meta-World's attribute names.
EXTRAS = {
    "target_to_obj_init": "_target_to_obj_init",
    "obj_to_target_init": "_obj_to_target_init",
    "dial_push_position": "dial_push_position",
    "handle_init_pos": "_handle_init_pos",
    "lever_pos_init": "_lever_pos_init",
    "peg_head_pos_init": "peg_head_pos_init",
    "stick_init_pos": "stick_init_pos",
    "window_handle_pos_init": "window_handle_pos_init",
}


# -- Meta-World's side ---------------------------------------------------------
def metaworld_env(task: str, seed: int):
    from metaworld import env_dict

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env._freeze_rand_vec = False
    env.seed(seed)
    return env


def benchmark_reset(env, rand_vec=None):
    """Meta-World's reset as its benchmarks use it: a vector drawn by an
    unfrozen reset (or given), then frozen and reset from."""
    if rand_vec is None:
        env._freeze_rand_vec = False
        env.reset()
        rand_vec = env._last_rand_vec.copy()
    env._last_rand_vec = np.array(rand_vec, dtype=np.float64)
    env._freeze_rand_vec = True
    obs, _ = env.reset()
    return rand_vec, obs


def initial_values(env) -> dict:
    """Meta-World's goal and initial values, under the port's info keys."""
    values = {
        "goal_pos": env._target_pos,
        "obj_init_pos": env.obj_init_pos,
        "init_tcp": env.init_tcp,
    }
    values |= {key: getattr(env, name, None) for key, name in EXTRAS.items()}
    return {
        k: np.array(v, dtype=np.float64) for k, v in values.items() if v is not None
    }


def expert_episode(env, task: str, steps: int, every: int):
    from metaworld import policies

    policy = policies.ENV_POLICY_MAP[task]()
    rand_vec, obs = benchmark_reset(env)
    bases, values = [], None
    for t in range(steps):
        action = np.asarray(policy.get_action(obs), dtype=np.float64)
        if t % every == 0:
            d = env.data
            bases.append(
                {
                    "t": t,
                    "qpos": d.qpos.copy(),
                    "qvel": d.qvel.copy(),
                    "warm": d.qacc_warmstart.copy(),
                    "action": action,
                    "prev_obs": env._prev_obs.copy(),
                }
            )
        obs, *_ = env.step(action)
        if values is None:  # bin-picking sets its margin at the first reward
            values = initial_values(env)
    return rand_vec, values, bases


def metaworld_eval(env, state: dict, values: dict):
    """Meta-World's observation, reward and info at a state, as its step
    computes them (the reward reads the clipped observation)."""
    d = env.data
    d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = (
        state["qpos"],
        state["qvel"],
        state["warm"],
    )
    mujoco.mj_forward(env.model, d)
    for key, name in EXTRAS.items():
        if key in values:
            setattr(
                env,
                name,
                values[key].copy() if values[key].ndim else float(values[key]),
            )
    env._prev_obs = state["prev_obs"].copy()
    obs = env._get_obs()
    space = env.sawyer_observation_space
    reward, info = env.evaluate_state(
        np.clip(obs, space.low, space.high), state["action"]
    )
    out = {"obs": obs, "reward": float(reward)}
    out |= {k: float(info[k]) for k in FLAGS + TERMS}
    return out, physics(d)


def physics(d) -> dict:
    """What the port's task code reads of the physics, from C MuJoCo."""
    arrays = {k: getattr(d, k).copy() for k in Data.ARRAYS}
    arrays["efc__force"], arrays["efc__type"], arrays["efc__id"] = (
        d.efc_force.copy(),
        d.efc_type.copy(),
        d.efc_id.copy(),
    )
    arrays["contact__geom"] = d.contact.geom.copy()
    arrays["contact__efc_address"] = d.contact.efc_address.copy()[:, None]
    return arrays


# -- the port's side -----------------------------------------------------------
@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Impl:
    """The MuJoCo Warp fields the port's contact test reads."""

    efc__force: jax.Array
    efc__type: jax.Array
    efc__id: jax.Array
    nefc: jax.Array
    contact__geom: jax.Array
    contact__efc_address: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Data:
    """Stands in for ``mjx.Data`` in the task code: C MuJoCo's arrays."""

    ARRAYS = (
        "qpos",
        "qvel",
        "xpos",
        "xquat",
        "xmat",
        "site_xpos",
        "site_xmat",
        "geom_xpos",
        "geom_xmat",
        "mocap_pos",
        "mocap_quat",
        "ctrl",
    )
    qpos: jax.Array
    qvel: jax.Array
    xpos: jax.Array
    xquat: jax.Array
    xmat: jax.Array
    site_xpos: jax.Array
    site_xmat: jax.Array
    geom_xpos: jax.Array
    geom_xmat: jax.Array
    mocap_pos: jax.Array
    mocap_quat: jax.Array
    ctrl: jax.Array
    _impl: Impl


def batch_data(rows: list[dict], size: int) -> Data:
    """Stack physics rows into one batch padded to ``size`` (fewer shapes,
    fewer compilations); efc and contact arrays padded to the batch's
    longest with rows no contact test counts."""
    rows = rows + [rows[-1]] * (size - len(rows))
    ne = _bucket(max(len(r["efc__force"]) for r in rows))
    nc = _bucket(max(len(r["contact__geom"]) for r in rows))

    def pad(a, n, fill):
        out = np.full((n,) + a.shape[1:], fill, dtype=a.dtype if a.size else np.float64)
        out[: len(a)] = a
        return out

    impl = Impl(
        efc__force=jnp.asarray(np.stack([pad(r["efc__force"], ne, 0.0) for r in rows])),
        efc__type=jnp.asarray(
            np.stack([pad(r["efc__type"].astype(np.int32), ne, -1) for r in rows])
        ),
        efc__id=jnp.asarray(
            np.stack([pad(r["efc__id"].astype(np.int32), ne, 0) for r in rows])
        ),
        nefc=jnp.asarray([len(r["efc__force"]) for r in rows]),
        contact__geom=jnp.asarray(
            np.stack(
                [
                    pad(r["contact__geom"].astype(np.int32), nc, -1).reshape(nc, 2)
                    for r in rows
                ]
            )
        ),
        contact__efc_address=jnp.asarray(
            np.stack(
                [
                    pad(r["contact__efc_address"].astype(np.int32), nc, -1).reshape(
                        nc, 1
                    )
                    for r in rows
                ]
            )
        ),
    )
    arrays = {k: jnp.asarray(np.stack([r[k] for r in rows])) for k in Data.ARRAYS}
    return Data(**arrays, _impl=impl)


def port_evaluator(env):
    """The port's observation, reward and metrics on a batch of states, as
    its ``step`` wires them (pads read at the current state)."""
    left, right = env._leftpad_body_id, env._rightpad_body_id

    def one(data, action, prev_obs, values):
        info = dict(
            values,
            prev_obs=prev_obs,
            path_length=jnp.array(1),
            init_left_pad=data.xpos[left],
            init_right_pad=data.xpos[right],
        )
        obs = env._get_obs(data, prev_obs, values["goal_pos"])
        reward, metrics = env.compute_reward(data, action, info)
        return {"obs": obs, "reward": reward} | {k: metrics[k] for k in FLAGS + TERMS}

    batched = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, None)))

    def run(rows, states, values):
        n = len(rows)
        size = _bucket(n)
        pad = lambda xs: np.stack(xs + [xs[-1]] * (size - n))
        with jax.enable_x64(True):
            out = batched(
                batch_data(rows, size),
                jnp.asarray(pad([s["action"] for s in states])),
                jnp.asarray(pad([s["prev_obs"] for s in states])),
                {k: jnp.asarray(v) for k, v in values.items()},
            )
            out = {k: np.asarray(v, np.float64) for k, v in out.items()}
        return [{k: v[i] for k, v in out.items()} for i in range(n)]

    return run


def _bucket(n: int) -> int:
    """Batch and buffer sizes rounded up to a power of two: few shapes, few
    compilations."""
    return 1 << max(4, (max(n, 1) - 1).bit_length())


# -- segments and their edges ----------------------------------------------------
def object_joints(model):
    """(qpos address, width, kind) of every joint after the arm's nine."""
    width = {0: 7, 1: 4, 2: 1, 3: 1}
    return [
        (
            int(model.jnt_qposadr[j]),
            width[int(model.jnt_type[j])],
            int(model.jnt_type[j]),
        )
        for j in range(model.njnt)
        if model.jnt_qposadr[j] >= 9
    ]


def segments(env, bases, values, rng):
    """Pairs of joint states (A, B) from each base; see the module docstring."""
    model, out = env.model, []
    fingers = [model.jnt_range[model.joint(n).id] for n in ("r_close", "l_close")]
    for i, a in enumerate(bases):
        ends = {}
        if i + 1 < len(bases):
            ends["next"] = bases[i + 1]["qpos"]
        solved = a["qpos"].copy()
        moved, onto = a["qpos"].copy(), a["qpos"].copy()
        for adr, w, kind in object_joints(model):
            solved[adr : adr + w] = bases[-1]["qpos"][adr : adr + w]
            if kind == 0:
                moved[adr : adr + 3] += rng.uniform(
                    [-0.06, -0.06, -0.02], [0.06, 0.06, 0.12]
                )
                onto[adr : adr + 3] = values["goal_pos"] + rng.uniform(-0.01, 0.01, 3)
            elif kind in (2, 3):  # a slide or hinge: anywhere in its range
                j = int(np.flatnonzero(model.jnt_qposadr == adr)[0])
                lo, hi = model.jnt_range[j] if model.jnt_limited[j] else (-0.5, 0.5)
                moved[adr] = rng.uniform(lo, hi)
        ends |= {"solved": solved, "moved": moved, "onto_goal": onto}
        closed = a["qpos"].copy()
        for k, (lo, hi) in enumerate(fingers):
            closed[7 + k] = (
                lo if abs(a["qpos"][7 + k] - lo) > abs(a["qpos"][7 + k] - hi) else hi
            )
        ends["fingers"] = closed
        arm = a["qpos"].copy()
        arm[:9] = bases[rng.integers(len(bases))]["qpos"][:9]
        ends["arm"] = arm
        for kind, b in ends.items():
            if np.max(np.abs(b - a["qpos"])) > 1e-9:
                out.append((kind, a, b, a["action"]))
        # The gripper effort the rewards read, from fully open to closed.
        a_open = dict(a, action=np.r_[a["action"][:3], -1.0])
        out.append(("effort", a_open, a["qpos"], np.r_[a["action"][:3], 1.0]))
    return out


def at(seg, lam: float) -> dict:
    """The state (joints and action) a fraction lam along a segment."""
    _, a, b, action = seg
    return dict(
        a,
        qpos=(1 - lam) * a["qpos"] + lam * b,
        action=(1 - lam) * a["action"] + lam * action,
        lam=float(lam),
    )


def normalise(env, state):
    q = state["qpos"]
    for adr, w, kind in object_joints(env.model):
        if kind in (0, 1):
            s = adr + 3 if kind == 0 else adr
            q[s : s + 4] /= np.linalg.norm(q[s : s + 4])
    return state


def differing(m: dict, p: dict) -> list[str]:
    """The outputs on which Meta-World (m) and the port (p) disagree at a
    state: a flag on the other side of 0.5, or a value beyond tolerance."""
    bad = [k for k in FLAGS if (m[k] > 0.5) != (p[k] > 0.5)]
    bad += [
        k
        for k in ("reward",) + FLAGS + TERMS
        if k not in bad and abs(m[k] - p[k]) > VALUE_TOL
    ]
    return bad + (["obs"] if np.max(np.abs(m["obs"] - p["obs"])) > OBS_TOL else [])


def channels(out: dict) -> dict:
    return {k: out[k] > 0.5 for k in FLAGS} | {"reward": out["reward"]}


def changed(c, va, vb) -> bool:
    return (va != vb) if c in FLAGS else abs(va - vb) > JUMP


def find_edges(evaluate, points, outs, iterations=40, cap=None):
    """Edges of every channel between neighbouring grid points of a segment,
    bisected together; kept are those still changing at width 2^-40 (jumps,
    not steep slopes). points: (segment index, lam); returns the same with
    the channel, and the brackets' count: the most at one width (peak), and
    those past ``cap`` (None: no cap), dropped unbisected (dropped), each an
    edge or a slope never followed to its end."""
    count = {"peak": 0, "dropped": 0}

    def capped(brackets):
        count["peak"] = max(count["peak"], len(brackets))
        if cap is not None and len(brackets) > cap:
            count["dropped"] += len(brackets) - cap
            return brackets[:cap]
        return brackets

    brackets = capped(
        [
            (
                c,
                points[i][0],
                points[i][1],
                points[i + 1][1],
                outs[i][c],
                outs[i + 1][c],
            )
            for i in range(len(points) - 1)
            if points[i][0] == points[i + 1][0]
            for c in outs[i]
            if changed(c, outs[i][c], outs[i + 1][c])
        ]
    )
    for _ in range(iterations):
        if not brackets:
            break
        mids = evaluate([(k, (lo + hi) / 2) for _, k, lo, hi, _, _ in brackets])
        nxt = []
        for (c, k, lo, hi, vlo, vhi), m in zip(brackets, map(channels, mids)):
            mid = (lo + hi) / 2
            if changed(c, vlo, m[c]):
                nxt.append((c, k, lo, mid, vlo, m[c]))
            if changed(c, m[c], vhi):
                nxt.append((c, k, mid, hi, m[c], vhi))
        brackets = capped(nxt)
    return sorted({(c, k, (lo + hi) / 2) for c, k, lo, hi, _, _ in brackets}), count


# -- one task --------------------------------------------------------------------
def port_env(task: str):
    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    return make(task, config=SawyerXYZConfig(partially_observable=False))


def trace_task(
    task: str,
    episodes: int,
    steps: int,
    every: int,
    grid: int,
    seed: int,
    port=None,
    max_brackets=MAX_BRACKETS,
) -> dict:
    """Both sides' task code over one task's states; ``port`` replaces the
    port's environment (a test plants faults in it). ``brackets_dropped``
    counts the brackets either side's bisection dropped past
    ``max_brackets``: when non-zero, the edges are incomplete."""
    env = metaworld_env(task, seed)
    port = port_env(task) if port is None else port
    run_port = port_evaluator(port)
    rng = np.random.default_rng(seed)
    gaps = {k: 0.0 for k in ("obs", "reward") + FLAGS + TERMS}
    worst, flag_counts = {}, {k: [0, 0] for k in FLAGS}
    disagreements, unmatched, n_states, n_edges, n_segments = [], [], 0, 0, 0
    by_flag, edges_by = {}, {}
    brackets = {name: {"peak": 0, "dropped": 0} for name in ("metaworld", "port")}

    for _ in range(episodes):
        _, values, bases = expert_episode(env, task, steps, every)
        segs = segments(env, bases, values, rng)
        n_segments += len(segs)
        # A segment's length: its largest joint motion (or the effort's 2).
        scale = [
            float(max(np.max(np.abs(b - a["qpos"])), np.max(np.abs(e - a["action"]))))
            for _, a, b, e in segs
        ]

        def states_at(points, segs=segs):
            return [
                normalise(env, at(segs[k], lam)) | {"segment": k} for k, lam in points
            ]

        def side(points, which, values=values):
            states = states_at(points)
            mw, rows = zip(*(metaworld_eval(env, s, values) for s in states))
            return (
                list(mw)
                if which == "metaworld"
                else run_port(list(rows), states, values)
            )

        points = [
            (k, lam) for k in range(len(segs)) for lam in np.linspace(0.0, 1.0, grid)
        ]
        states = states_at(points)
        mw, rows = zip(*(metaworld_eval(env, s, values) for s in states))
        mw, pt = list(mw), run_port(list(rows), states, values)
        found = {}
        for name, outs in (("metaworld", mw), ("port", pt)):
            found[name], count = find_edges(
                lambda p, name=name: side(p, name),
                points,
                [channels(o) for o in outs],
                cap=max_brackets,
            )
            brackets[name] = {
                "peak": max(brackets[name]["peak"], count["peak"]),
                "dropped": brackets[name]["dropped"] + count["dropped"],
            }
        n_edges += len(found["metaworld"])
        for c, _, _ in found["metaworld"]:
            edges_by[c] = edges_by.get(c, 0) + 1
        for name, other in (("metaworld", "port"), ("port", "metaworld")):
            for c, k, lam in found[name]:
                near = [
                    abs(lam - l2) for c2, k2, l2 in found[other] if (c2, k2) == (c, k)
                ]
                off = min(near) * scale[k] if near else None
                if c != "grasp_success" and (off is None or off > EDGE_TOL):
                    unmatched.append(
                        {
                            "side": name,
                            "channel": c,
                            "segment": segs[k][0],
                            "t": segs[k][1]["t"],
                            "lam": lam,
                            "off": off,
                        }
                    )
        # Both sides 3 micrometres (in the segment's largest joint motion)
        # either side of every edge either side found.
        probe = sorted(
            {
                (k, min(1.0, max(0.0, lam + sign * 3e-6 / scale[k])))
                for name in found
                for _, k, lam in found[name]
                for sign in (-1, 1)
            }
        )
        if probe:
            more = states_at(probe)
            m2, r2 = zip(*(metaworld_eval(env, s, values) for s in more))
            states, mw, pt = (
                states + more,
                mw + list(m2),
                pt + run_port(list(r2), more, values),
            )
        for s, m, p in zip(states, mw, pt):
            n_states += 1
            where = {"segment": segs[s["segment"]][0], "t": s["t"], "lam": s["lam"]}
            for k in FLAGS:
                flag_counts[k][int(m[k] > 0.5)] += 1
            for k in ("obs", "reward") + FLAGS + TERMS:
                g = float(np.max(np.abs(np.asarray(m[k]) - p[k])))
                if g > gaps[k]:
                    gaps[k] = g
                    worst[k] = where | {
                        "metaworld": np.round(np.atleast_1d(m[k]), 6).tolist(),
                        "port": np.round(np.atleast_1d(p[k]), 6).tolist(),
                    }
            bad = differing(m, p)
            for k in bad:
                by_flag[k] = by_flag.get(k, 0) + 1
            # grasp_success is a diagnostic the port does not reproduce
            # (docs/differences.md): counted, not listed.
            if set(bad) - {"grasp_success"}:
                disagreements.append(
                    where
                    | {"differ": bad}
                    | {
                        k: (round(float(m[k]), 6), round(float(p[k]), 6))
                        for k in ("reward",) + FLAGS + TERMS
                    }
                )
    return {
        "task": task,
        **compare_sources(env, port),
        "segments": n_segments,
        "states": n_states,
        "edges_metaworld": n_edges,
        "edges_by_channel": edges_by,
        "brackets": brackets,
        "max_brackets": max_brackets,
        "brackets_dropped": sum(b["dropped"] for b in brackets.values()),
        "n_unmatched_edges": len(unmatched),
        "unmatched_edges": unmatched[:30],
        "gaps": gaps,
        "worst": worst,
        "flag_counts": flag_counts,
        "differing_states": by_flag,
        "n_disagreements": len(disagreements),
        "disagreements": disagreements[:30],
    }


# -- comparisons in the source ------------------------------------------------
def comparisons(obj, roots) -> dict:
    """Every comparison against a number in a side's reward and success code:
    (operator, number) -> source lines, with the number on the right (see
    ``number`` for what counts as one). Calls are followed into methods and
    into the packages' functions; asserts are skipped, and Meta-World's
    reward keeps its "v2" branch. Not seen: a threshold picked by a branch
    (``a if c else b``, ``jnp.where``) or computed from a non-constant; the
    state traces cross those."""
    import ast
    import inspect
    import sys
    import textwrap

    ops = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
    flip = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
    ours = ("metaworld", "metaworld_mjx")
    local, scope = {}, {}
    # Calls that only wrap a number: the port writes float32 constants so.
    wrappers = {"as_f32", "float32", "float64", "array", "asarray", "float"}
    arithmetic = {
        ast.Add: float.__add__,
        ast.Sub: float.__sub__,
        ast.Mult: float.__mul__,
        ast.Div: float.__truediv__,
    }

    def scalar(v):
        """A Python, NumPy or JAX number (one element), as a float."""
        if type(v) in (int, float):
            return float(v)
        if isinstance(v, (np.generic, np.ndarray, jax.Array)) and np.size(v) == 1:
            return (
                float(np.asarray(v).reshape(()))
                if np.asarray(v).dtype.kind in "iuf"
                else None
            )
        return None

    def number(node):
        """The number an expression stands for, if it is a constant: a
        literal, a local or module name, an attribute of self, of a class or
        of a module, a number
        wrapped in as_f32/jnp.float32/np.array..., or arithmetic of these."""
        if isinstance(node, ast.Name):
            return local.get(node.id, scalar(scope.get(node.id)))
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = number(node.operand)
            return None if v is None else -v
        if isinstance(node, ast.BinOp) and type(node.op) in arithmetic:
            a, b = number(node.left), number(node.right)
            if a is None or b is None or (isinstance(node.op, ast.Div) and b == 0):
                return None
            return arithmetic[type(node.op)](a, b)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            # self.X, cls.X, ClassName.X, module.X
            owner = (
                obj if node.value.id in ("self", "cls") else scope.get(node.value.id)
            )
            return None if owner is None else scalar(getattr(owner, node.attr, None))
        if isinstance(node, ast.Call) and len(node.args) == 1:
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            return number(node.args[0]) if name in wrappers else None
        return None

    def definition(item):
        """(function node, line offset, file, globals) of a method name or a
        function, if it is the packages' own code."""
        if isinstance(item, str):
            for cls in type(obj).__mro__:
                if item in vars(cls) and cls.__module__.split(".")[0] in ours:
                    lines, first = inspect.getsourcelines(cls)
                    for node in ast.parse(textwrap.dedent("".join(lines))).body[0].body:
                        if isinstance(node, ast.FunctionDef) and node.name == item:
                            return (
                                node,
                                first - 1,
                                inspect.getsourcefile(cls),
                                vars(sys.modules[cls.__module__]),
                            )
            return None
        if inspect.isfunction(item) and item.__module__.split(".")[0] in ours:
            lines, first = inspect.getsourcelines(item)
            return (
                ast.parse(textwrap.dedent("".join(lines))).body[0],
                first - 1,
                inspect.getsourcefile(item),
                item.__globals__,
            )
        return None

    found, seen, todo = {}, set(), list(roots)
    while todo:
        item = todo.pop()
        got = None if item in seen else definition(item)
        seen.add(item)
        if got is None:
            continue
        tree, first, path, names = got
        local.clear()
        names = dict(names)
        scope.clear()
        scope.update(names)
        for node in ast.walk(tree):  # imports inside the function
            if isinstance(node, ast.ImportFrom) and node.module:
                module = __import__(node.module, fromlist=["_"])
                names |= {
                    a.asname or a.name: getattr(module, a.name, None)
                    for a in node.names
                }
        args = tree.args
        for arg, default in zip(
            (args.posonlyargs + args.args)[::-1], args.defaults[::-1]
        ):
            if number(default) is not None:
                local[arg.arg] = number(default)
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            if default is not None and number(default) is not None:
                local[arg.arg] = number(default)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if (
                    len(targets) == 1
                    and isinstance(targets[0], ast.Name)
                    and number(node.value) is not None
                ):
                    local[targets[0].id] = number(node.value)
        body = tree
        for node in ast.walk(tree):  # Meta-World: only the "v2" reward
            if isinstance(node, ast.If) and "reward_function_version" in ast.unparse(
                node.test
            ):
                body = ast.Module(body=node.body, type_ignores=[])
                break
        # Argument checks (assert, or an if that only raises) are not task logic.
        asserted = {
            id(n)
            for a in ast.walk(body)
            if isinstance(a, ast.Assert)
            for n in ast.walk(a)
        }
        asserted |= {
            id(n)
            for a in ast.walk(body)
            if isinstance(a, ast.If) and all(isinstance(b, ast.Raise) for b in a.body)
            for n in ast.walk(a.test)
        }
        for node in ast.walk(body):
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                    target = names.get(f.value.id)
                    if inspect.ismodule(target):
                        todo.append(getattr(target, f.attr, None))
                    else:  # self.m(), cls.m(), ClassName.m()
                        todo.append(f.attr)
                elif isinstance(f, ast.Name):
                    todo.append(names.get(f.id))
            if isinstance(node, ast.Compare) and id(node) not in asserted:
                operands = [node.left, *node.comparators]
                for op, left, right in zip(node.ops, operands, operands[1:]):
                    if type(op) not in ops:
                        continue
                    if number(right) is not None:
                        key = (ops[type(op)], same_in_float32(number(right)))
                    elif number(left) is not None:
                        key = (flip[ops[type(op)]], same_in_float32(number(left)))
                    else:
                        continue
                    found.setdefault(key, []).append(
                        f"{path.rsplit('/', 1)[-1]}:{first + node.lineno}"
                    )
    return found


def same_in_float32(value: float) -> float:
    """A threshold to 7 significant digits: the port's float32 constant and
    Meta-World's float64 one are the same threshold; 0.069 and 0.07 are not."""
    return float(f"{value:.7g}")


def compare_sources(mw_env, port) -> dict:
    mw = comparisons(mw_env, ["evaluate_state", "compute_reward"])
    pt = comparisons(port, ["compute_reward"])
    return {
        "comparisons_only_metaworld": {
            f"{o} {c}": v for (o, c), v in mw.items() if (o, c) not in pt
        },
        "comparisons_only_port": {
            f"{o} {c}": v for (o, c), v in pt.items() if (o, c) not in mw
        },
    }


# -- resets ----------------------------------------------------------------------
def trace_resets(task: str, n: int, seed: int) -> dict:
    """The port's reset (MuJoCo Warp, float32) from Meta-World's vectors."""
    env = metaworld_env(task, seed)
    rows = [benchmark_reset(env) + (initial_values(env),) for _ in range(n)]
    port = port_env(task)
    keys = jax.random.split(jax.random.key(seed), n)
    states = jax.jit(jax.vmap(port.reset))(
        keys, jnp.asarray(np.stack([r[0] for r in rows]))
    )
    gaps = {
        "obs": float(
            np.max(np.abs(np.asarray(states.obs) - np.stack([r[1] for r in rows])))
        )
    }
    for key in rows[0][2]:
        if key in states.info:
            mw = np.stack([np.atleast_1d(r[2][key]) for r in rows])
            gaps[key] = float(
                np.max(np.abs(np.asarray(states.info[key]).reshape(mw.shape) - mw))
            )
        else:
            gaps[key] = None
    return {"reset_vectors": n, "reset_gaps": gaps}


def trace_draws(task: str, n: int, seed: int, frozen: int = 200) -> dict:
    """The port's reset distribution against Meta-World's."""
    from scipy.stats import ks_2samp

    env = metaworld_env(task, seed)
    mw = np.stack([benchmark_reset(env)[0] for _ in range(n)])
    port = port_env(task)
    keys = jax.random.split(jax.random.key(seed), n)
    pt = np.asarray(
        jax.jit(jax.vmap(port.sample_reset_state))(keys)["rand_vec"], np.float64
    )
    low, high = (np.asarray(b, np.float64) for b in port.random_reset_bounds())
    space = env._random_reset_space
    out = {
        "bounds_gap": float(
            max(np.max(np.abs(low - space.low)), np.max(np.abs(high - space.high)))
        )
    }
    out["ks_p_min"] = float(
        min(
            ks_2samp(mw[:, i], pt[:, i]).pvalue
            for i in range(mw.shape[1])
            if space.high[i] > space.low[i]
        )
    )
    if mw.shape[1] >= 6:
        dist = lambda v: np.linalg.norm(v[:, :2] - v[:, -3:-1], axis=1)
        out["xy_dist_min"] = (float(dist(mw).min()), float(dist(pt).min()))
        out["xy_dist_ks_p"] = float(ks_2samp(dist(mw), dist(pt)).pvalue)
    # Meta-World's rejection loops redraw from _get_state_rand_vec; frozen,
    # it returns the same vector, so a second call in one reset_model is a
    # rejection (the loop would spin forever: stopped at the extra call).
    draw, calls, budget = env._get_state_rand_vec, [], 10**6

    def counted():
        calls.append(1)
        if len(calls) > budget:
            raise StopIteration
        return draw()

    env._get_state_rand_vec = counted
    benchmark_reset(env, mw[0])
    budget, calls[:] = len(calls), []  # calls a reset makes for an accepted vector
    rejected = 0
    for v in pt[:frozen]:
        calls.clear()
        try:
            benchmark_reset(env, v)
        except StopIteration:
            rejected += 1
    out["port_draws_metaworld_rejects"] = (rejected, min(frozen, n))
    return out


def finished_tasks(path: str | None) -> set[str]:
    """The tasks whose rows ``path`` holds already, so that a restarted run
    resumes after them; a last row cut short by the stop is removed."""
    if not path or not os.path.exists(path):
        return set()
    with open(path) as handle:
        text = handle.read()
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        with open(path, "w") as handle:
            handle.write(whole)
    return {json.loads(line)["task"] for line in whole.splitlines() if line}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--every", type=int, default=20)
    parser.add_argument("--grid", type=int, default=17)
    parser.add_argument("--resets", type=int, default=0)
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-brackets", type=int, default=MAX_BRACKETS)
    parser.add_argument("--out")
    args = parser.parse_args()
    commit = committed()  # before the run: a refusal costs nothing
    done = finished_tasks(args.out)
    for task in args.task:
        if task in done:
            print(f"{task}: in {args.out} already", flush=True)
            continue
        row = trace_task(
            task,
            args.episodes,
            args.steps,
            args.every,
            args.grid,
            args.seed,
            max_brackets=args.max_brackets,
        )
        if row["brackets_dropped"]:
            print(
                f"WARNING {task}: {row['brackets_dropped']} brackets dropped past "
                f"{args.max_brackets} ({row['brackets']}): edges incomplete",
                flush=True,
            )
        if args.resets:
            row |= trace_resets(task, args.resets, args.seed)
        if args.draws:
            row |= trace_draws(task, args.draws, args.seed)
        row |= {"commit": commit, **_environment(), "args": vars(args) | {"task": task}}
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in row
                    if k not in ("disagreements", "unmatched_edges", "worst")
                }
            ),
            flush=True,
        )
        if args.out:
            with open(args.out, "a") as handle:
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

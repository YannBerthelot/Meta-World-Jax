"""The MuJoCo model, field by field: Meta-World against metaworld-mjx.

Meta-World's reset moves bodies and sites in the model itself, so the model a
task steps with is the one after its reset. For each task and a few reset
vectors (drawn and frozen as Meta-World's benchmarks do), Meta-World's
``env.model`` after its reset is compared with two models of the port:

- ``loaded``: the ``mujoco.MjModel`` the port loads (``env.mj_model``), in
  float64. It is the model before any reset, so entries Meta-World's reset
  moved are left to the next comparison (class ``reset``).
- ``episode``: the ``mjx.Model`` the port steps that episode with
  (``state.model`` after ``reset(key, rand_vec)``), float32 on MuJoCo Warp.

Every field either side exposes is compared: all of ``MjModel``'s array and
scalar attributes, ``opt``, ``stat`` and ``vis``, and on the port's side the
``mjx.Model`` fields, its ``opt``, ``stat`` and the Warp-private fields that
share a name with a C field. Integers exactly; floats to ``RTOL`` (float32
rounding of a float64 value is at most 2**-24 relative) and, on entries a
reset moves, also ``ATOL_RESET`` (the port computes them in float32 from a
float32 reset vector: a few roundings of numbers below 2 m, under 1e-6 m).

A third comparison, ``derived``, covers Warp's fields that have no C
counterpart: ``mjx.put_model`` of Meta-World's model after its reset, with
the documented changes applied, against the port's episode model.

Each difference is ``documented`` (the changes in docs/differences.md, in
``DOCUMENTED``), ``reset`` (see above) or ``undocumented``, with the part of
the simulation it can affect (``kind``).

    python tools/model_diff.py --tasks reach-v3 push-v3 --resets 3 --out diff.jsonl
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import enum
import json

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from checkout import committed
from same_policy import _environment

RTOL = 2.0**-23
ATOL_RESET = 1e-6
NATIVECCD = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
#: Added by mjx.put_model for Warp, which has no constraint islands; C MuJoCo
#: solves each island on its own (engine_forward.c, mj_fwdConstraint / solveIslandTask).
ISLAND = int(mujoco.mjtDisableBit.mjDSBL_ISLAND)
#: MuJoCo Warp's print when the solver stops at its iteration limit, which the
#: port switches off (it runs 6 iterations on purpose); no physics reads it.
from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType

ITERATIONS_WARNING = int(OverflowType.ITERATIONS)
#: The port's documented changes to Meta-World's model (docs/differences.md):
#: field -> (the port's value, or for flags the bits it may add; where).
DOCUMENTED = {
    "opt.iterations": (6, "Solver: 6 Newton iterations"),
    "opt.ls_iterations": (6, "Solver: 6 line-search iterations"),
    "opt.disableflags": (
        NATIVECCD | ISLAND,
        "Contacts: native CCD off; Solver: no islands",
    ),
    # For this flag field, the bits the port may remove.
    "opt.warn_overflow": (ITERATIONS_WARNING, "Solver: no iteration-limit print"),
}
#: Goal-marker sites the port places differently from Meta-World (it moves the
#: marker of the other goal away, Meta-World leaves it where the XML puts it).
#: Nothing reads them but a renderer (docs/differences.md, Rendering only).
RENDERING_ONLY_SITES = {
    "door-lock-v3": {"goal_lock", "goal_unlock"},
    "door-unlock-v3": {"goal_lock", "goal_unlock"},
    "faucet-open-v3": {"goal_open", "goal_close"},
    "faucet-close-v3": {"goal_open", "goal_close"},
}
#: C fields the mjx.Model does not carry that are non-zero in Meta-World's
#: models (by prefix), and why MuJoCo Warp's physics does without them. An
#: absent contact or dynamics field not listed here, or listed but non-zero
#: where it should be zero, is reported as undocumented.
ABSENT_REVIEWED = {
    "B_": "C's sparse body-dof pattern; Warp builds its own (M_*, body_tree)",
    "bvh_": "C's midphase trees; Warp has its own broadphase",
    "body_bvh": "C's midphase trees",
    "nbvh": "C's midphase trees",
    "actuator_plugin": "-1: no plugin",
    "body_plugin": "-1: no plugin",
    "geom_plugin": "-1: no plugin",
    "actuator_user": "user data, read by no MuJoCo routine",
    "nuser_": "user data sizes",
    "narena": "C buffer size",
    "nbuffer": "C buffer size",
    "nconmax": "C buffer size",
    "njmax": "C buffer size",
    "nemax": "C size",
    "nnames": "names",
    "npaths": "paths",
    "opt.o_": "contact override values, used only with mjENBL_OVERRIDE (off)",
    "opt.noslip_tolerance": "noslip solver off (opt.noslip_iterations 0)",
    "mesh_facenormal": "C's printing only",
    "mesh_facenum": "C mesh layout",
    "mesh_pathadr": "file names",
    "mesh_scale": "applied at compile to mesh_vert",
    "jnt_actuatorid": "C reads it to add actuator_damping/armature, all zero here",
    "tree_bodyadr": "C's sleeping (off) and islands",
    # MuJoCo 4.
    "actuator_outadr": "one force output an actuator (nout = nu): Warp's per-actuator fields",
    "actuator_outnum": "one force output an actuator (nout = nu)",
    "nout": "one force output an actuator (nout = nu)",
    "mesh_extrema": "C's support-function shortcut; Warp searches its own way",
    "geom_castshadow": "rendering only",
}
#: Fields that hold asset file paths and their sizes: MuJoCo 4 records the
#: resolved paths, and the port loads its own copies of Meta-World's assets
#: from its package, so they differ by install location only.
PATH_FIELDS = (
    "paths",
    "npaths",
    "nbuffer",
    "mesh_pathadr",
    "tex_pathadr",
    "hfield_pathadr",
    "skin_pathadr",
)
#: Field prefixes whose leading index is not mjOBJ_<PREFIX>.
OBJECT_NAMES = {
    "jnt": "JOINT",
    "eq": "EQUALITY",
    "cam": "CAMERA",
    "mat": "MATERIAL",
    "tex": "TEXTURE",
}
#: By prefix; rendering is tested first, so geom_rgba and the like are not contacts.
CONTACT_PREFIXES = ("geom_", "pair_", "exclude_", "mesh_", "opt.o_", "opt.ccd")
RENDERING_PREFIXES = ("vis.", "cam_", "light_", "mat_", "tex_", "skin_", "nvis")


def kind(field: str) -> str:
    """The part of the simulation a field can affect."""
    if field.startswith(RENDERING_PREFIXES) or field.endswith(
        ("_rgba", "_matid", "_group")
    ):
        return "rendering"
    if field.startswith(("name", "paths", "text_", "signature")):
        return "metadata"
    if field.startswith(CONTACT_PREFIXES):
        return "contacts"
    if field.startswith("site_"):
        return "observation"  # sites carry no mass or contacts: rewards read them
    return "dynamics"


def _as_array(value) -> np.ndarray | None:
    if isinstance(value, enum.Enum):
        value = value.value
    if isinstance(value, (bytes, str)):
        return np.frombuffer(
            value.encode() if isinstance(value, str) else value, np.uint8
        )
    if isinstance(value, (bool, int, float, np.number, np.ndarray, jax.Array)):
        array = np.asarray(value)
        return array.astype(np.int64) if array.dtype.kind in "biu" else array
    return None


def struct_fields(obj, prefix: str = "", depth: int = 0) -> dict[str, np.ndarray]:
    """Every array or scalar attribute of a MuJoCo struct, nested ones too."""
    fields = {}
    for name in dir(obj):
        if name.startswith("_"):
            continue
        value = getattr(obj, name)
        if callable(value) and not isinstance(value, enum.Enum):
            continue
        array = _as_array(value)
        if array is not None:
            fields[prefix + name] = array
        elif (
            depth < 3
            and hasattr(value, "__dir__")
            and not isinstance(value, (list, tuple, dict))
        ):
            fields.update(struct_fields(value, f"{prefix}{name}.", depth + 1))
    return fields


def c_fields(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """``struct_fields`` of a C model, with the value Warp derives from
    ``opt.impratio`` (mujoco_warp's io.put_model) for its private field."""
    fields = struct_fields(model)
    fields["opt.impratio->invsqrt"] = np.asarray(
        1.0 / np.sqrt(np.maximum(model.opt.impratio, mujoco.mjMINVAL))
    )
    return fields


def mjx_fields(model, reference: dict) -> tuple[dict[str, np.ndarray], list[str]]:
    """The mjx.Model's fields under the names of ``struct_fields(MjModel)``,
    shaped as C's; and the names that have no C counterpart."""
    flat, unmatched = {}, []
    groups = [
        ("", model),
        ("opt.", model.opt),
        ("stat.", model.stat),
        ("", model._impl),
        ("opt.", model.opt._impl),
    ]
    for prefix, obj in groups:
        for field in dataclasses.fields(obj):
            name = prefix + field.name
            if name in flat or name in unmatched:
                # The public field wins: Warp's _impl layout of M_colind and
                # the like is not C's and must not overwrite it.
                unmatched.append(f"{name} (_impl)")
                continue
            if field.name in ("_impl", "_sizes", "opt", "stat"):
                continue
            array = _as_array(getattr(obj, field.name))
            if name == "opt.impratio_invsqrt":
                flat["opt.impratio->invsqrt"] = array
            elif name not in reference or array is None:
                unmatched.append(name)
            elif array.size == reference[name].size:
                flat[name] = array.reshape(reference[name].shape)
            else:
                unmatched.append(
                    f"{name} (shape {array.shape} vs {reference[name].shape})"
                )
    return flat, unmatched


def _documented(field: str, reference: np.ndarray, port: np.ndarray) -> str | None:
    if field not in DOCUMENTED:
        return None
    value, where = DOCUMENTED[field]
    if field == "opt.disableflags":
        added, removed = int(port) & ~int(reference), int(reference) & ~int(port)
        return where if not removed and not added & ~value else None
    if field.startswith("opt.warn_overflow"):
        added, removed = int(port) & ~int(reference), int(reference) & ~int(port)
        return where if not added and not removed & ~value else None
    return where if np.all(port == value) else None


def _entry_names(model: mujoco.MjModel, field: str, indices: np.ndarray) -> list:
    """The names of the objects whose entries differ (rows of a per-object field)."""
    prefix = field.split("_")[0]
    obj = getattr(
        mujoco.mjtObj, "mjOBJ_" + OBJECT_NAMES.get(prefix, prefix.upper()), None
    )
    if obj is None or "." in field or indices.shape[1] == 0:
        return []
    return [mujoco.mj_id2name(model, obj, int(i)) for i in indices[:, 0]]


def _flag_bits(a: np.ndarray, b: np.ndarray, flags) -> str:
    changed = int(a) ^ int(b)
    return " ".join(
        ("+" if int(b) & bit else "-") + flags(bit).name
        for bit in (1 << i for i in range(32))
        if changed & bit
    )


def _difference(field: str, cls: str, note: str, **detail) -> dict:
    return {"field": field, "class": cls, "kind": kind(field), "note": note, **detail}


def _absent(field: str, value: np.ndarray) -> dict:
    """A C field the port's model does not carry: MuJoCo Warp never reads it."""
    nonzero = bool(np.any(value != 0))
    why = next((w for p, w in ABSENT_REVIEWED.items() if field.startswith(p)), None)
    physics = kind(field) in ("contacts", "dynamics")
    cls = "undocumented" if nonzero and physics and not why else "absent"
    note = "non-zero" if nonzero else "zero or empty"
    return _difference(field, cls, note + (f": {why}" if nonzero and why else ""))


def compare(
    reference: dict, port: dict, model: mujoco.MjModel, moved: dict, loaded: bool
) -> list[dict]:
    """Differences between two flattened models, classified.

    ``moved`` maps a field to the entries a reset moved; on the loaded model
    those are left to the episode comparison (class ``reset``), on the
    episode model they get ``ATOL_RESET``.
    """
    differences = []
    for field in sorted(set(reference) | set(port)):
        if field in PATH_FIELDS:
            continue
        if field not in port:
            differences.append(_absent(field, reference[field]))
            continue
        if field not in reference:
            differences.append(_difference(field, "undocumented", "only on the port"))
            continue
        a, b = reference[field], port[field]
        if a.shape != b.shape:
            note = f"shape {a.shape} vs {b.shape}"
            differences.append(_difference(field, "undocumented", note))
            continue
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        gap = np.abs(a64 - b64)
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            limit = 0.0 if loaded else RTOL * np.abs(a64)
            if not loaded and field in moved:
                limit = limit + ATOL_RESET * moved[field]
            mask = ~(gap <= limit) & ~(np.isnan(a64) & np.isnan(b64))
        else:
            mask = a != b
        reset = moved.get(field) if loaded else None
        parts = (
            [("rest", mask)]
            if reset is None
            else [
                ("reset", mask & reset),
                ("rest", mask & ~reset),
            ]
        )
        for cls, part in parts:
            if not part.any():
                continue
            where = _documented(field, a, b) if cls == "rest" else None
            shown = np.argwhere(part)[:8] if part.ndim else np.zeros((1, 0), int)
            index = tuple(shown.T) if part.ndim else ()
            note = where or ""
            if field in ("opt.disableflags", "opt.enableflags"):
                flags = mujoco.mjtDisableBit if "dis" in field else mujoco.mjtEnableBit
                note = f"{note} bits {_flag_bits(a, b, flags)}".strip()
            if cls == "rest":
                cls = "documented" if where else "undocumented"
            differences.append(
                _difference(
                    field,
                    cls,
                    note,
                    entries=int(part.sum()),
                    indices=shown.tolist(),
                    names=_entry_names(model, field, shown),
                    metaworld=np.asarray(a[index]).tolist(),
                    port=np.asarray(b[index]).tolist(),
                    max_abs=float(gap[part].max()),
                )
            )
    return differences


def moved_entries(before: dict, after: dict) -> dict[str, np.ndarray]:
    """The entries that differ between two flattened models (a reset's moves)."""
    moved = {}
    for field, a in after.items():
        b = before.get(field)
        if b is not None and b.shape == a.shape:
            mask = np.abs(a.astype(np.float64) - b.astype(np.float64)) > 0
            if mask.any():
                moved[field] = mask
    return moved


def metaworld_models(task: str, resets: int, seed: int):
    """Meta-World's model as built, then after each benchmark reset."""
    from metaworld import env_dict

    env = env_dict.ALL_V3_ENVIRONMENTS[task]()
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    built = copy.copy(env.model)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(seed)
    out = []
    for _ in range(resets):
        env._freeze_rand_vec = False
        env.reset()
        rand_vec = env._last_rand_vec.copy()
        env._freeze_rand_vec = True
        env.reset()
        out.append((rand_vec, copy.copy(env.model)))
    return built, out


def with_documented_changes(model: mujoco.MjModel, config) -> mujoco.MjModel:
    """Meta-World's model with the changes docs/differences.md lists for the
    C model (the config's solver iterations, native CCD off), made here
    rather than by the port's loader. mjDSBL_ISLAND is not set: it is added
    later, by ``mjx.put_model``."""
    model = copy.copy(model)
    model.opt.iterations = config.solver_iterations
    model.opt.ls_iterations = config.ls_iterations
    model.opt.disableflags |= NATIVECCD
    return model


#: What the port's contact exclusions change in the model: the exclusion
#: itself, the names (each excluded geom's unnamed body takes its name), and
#: the geom pairs MuJoCo Warp's put_model derives from the exclusions.
EXCLUSION_FIELDS = ("nexclude", "exclude_", "name", "nnames", "nbuffer", "signature",
                    "nxn_", "geom_pair_type_count")  # fmt: skip


def exclusion_note(env, model: mujoco.MjModel) -> str | None:
    """The port's documented exclusions (EXCLUDED_PAIRS), if its model holds
    exactly them and differs from Meta-World's in names by only the bodies
    they name; else None, and the differences stay undocumented."""
    pairs = env.EXCLUDED_PAIRS
    port = env.mj_model
    if not pairs:
        return None
    expected, named = [], {}
    for body, geom in pairs:
        b1, b2 = model.body(body).id, int(model.geom_bodyid[model.geom(geom).id])
        expected.append((min(b1, b2) << 16) + max(b1, b2))
        named[b2] = model.body(b2).name or geom
    if sorted(port.exclude_signature.tolist()) != sorted(expected):
        return None
    for obj, count in ((mujoco.mjtObj.mjOBJ_BODY, model.nbody), (mujoco.mjtObj.mjOBJ_GEOM, model.ngeom),
                       (mujoco.mjtObj.mjOBJ_SITE, model.nsite), (mujoco.mjtObj.mjOBJ_JOINT, model.njnt)):  # fmt: skip
        for i in range(count):
            want = (
                named.get(i, mujoco.mj_id2name(model, obj, i))
                if obj == mujoco.mjtObj.mjOBJ_BODY
                else mujoco.mj_id2name(model, obj, i)
            )
            if mujoco.mj_id2name(port, obj, i) != want:
                return None
    return "Contacts: excluded flush pairs " + ", ".join(f"{a}/{b}" for a, b in pairs)


def ignored_sites(task: str, model: mujoco.MjModel) -> np.ndarray:
    """(nsite, 1) mask of the sites whose ``site_pos`` differences change no
    physics, reward or observation: the rendering-only markers, and sites
    compiled in their body's frame, whose ``site_pos`` C MuJoCo never reads."""
    names = RENDERING_ONLY_SITES.get(task, set())
    return np.array(
        [
            model.site(i).name in names or int(model.site_sameframe[i]) in (1, 2)
            for i in range(model.nsite)
        ]
    )[:, None]


def site_note(task: str, model: mujoco.MjModel, names: list) -> str | None:
    """Why a ``site_pos`` difference on these sites is documented, if it is."""
    if not names:
        return None
    ignored = ignored_sites(task, model)[:, 0]
    if not all(ignored[model.site(n).id] for n in names):
        return None
    return (
        "Rendering only (docs/differences.md): markers, or same-frame sites C ignores"
    )


def diff_task(task: str, resets: int, seed: int) -> list[dict]:
    from mujoco import mjx

    from metaworld_mjx import make
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

    built, references = metaworld_models(task, resets, seed)
    config = SawyerXYZConfig(partially_observable=False)
    env = make(task, config=config)
    reset = jax.jit(env.reset)
    loaded = c_fields(env.mj_model)
    loaded_mjx, _ = mjx_fields(env.mjx_model, loaded)
    rows = []
    for i, (rand_vec, model) in enumerate(references):
        reference = c_fields(model)
        moved_mw = moved_entries(c_fields(built), reference)
        state = reset(jax.random.key(0), jnp.asarray(rand_vec))
        episode, unmatched = mjx_fields(state.model, reference)
        moved = moved_entries(loaded_mjx, episode)
        for field, mask in moved_mw.items():
            moved[field] = moved.get(field, np.zeros_like(mask)) | mask
        # The float32 placement error on what either reset moved.
        ignored = ignored_sites(task, model)
        reset_gap = max(
            (
                float(
                    np.abs(reference[f] - episode[f])[
                        m & ~(ignored if f == "site_pos" else False)
                    ].max(initial=0.0)
                )
                for f, m in moved.items()
                if f in episode
            ),
            default=0.0,
        )
        intended = mjx.put_model(with_documented_changes(model, config), impl="warp")
        port_leaves = _warp_only_leaves(state.model, unmatched)
        intended_leaves = _warp_only_leaves(intended, unmatched)
        for name, found in (
            ("loaded", compare(reference, loaded, model, moved_mw, loaded=True)),
            ("episode", compare(reference, episode, model, moved, loaded=False)),
            ("derived", compare(intended_leaves, port_leaves, model, {}, loaded=False)),
        ):
            # Fields Warp does not carry are listed by name, and with the names of
            # Warp's own fields only on a task's first reset: the model's layout
            # does not change with the reset vector.
            if name == "loaded" and i > 0:
                continue  # the loaded model does not change with the reset
            excluded = exclusion_note(env, model)
            for d in found:
                names = d.get("names", [])
                if d["field"] == "site_pos" and d["class"] == "undocumented":
                    why = site_note(task, model, names)
                    if why:
                        d["class"], d["note"] = "documented", why
                if (
                    excluded
                    and d["class"] == "undocumented"
                    and d["field"].startswith(EXCLUSION_FIELDS)
                ):
                    d["class"], d["note"] = "documented", excluded
            absent = [d for d in found if d["class"] == "absent"]
            first = i == 0
            differences = [d for d in found if d["class"] != "absent"]
            rows.append(
                {
                    "task": task,
                    "comparison": name,
                    "reset": i,
                    "seed": seed,
                    "rand_vec": np.asarray(rand_vec).tolist(),
                    "reset_gap_max": reset_gap,
                    "moved": {f: int(m.sum()) for f, m in moved.items()},
                    "undocumented": sum(
                        d["class"] == "undocumented" for d in differences
                    ),
                    "differences": differences,
                    "absent_zero": sum(d["note"] == "zero or empty" for d in absent),
                    "absent_nonzero": [
                        d["field"]
                        for d in absent
                        if d["note"] != "zero or empty" and first
                    ],
                    "fields_compared": len(
                        reference if name != "derived" else intended_leaves
                    ),
                    "unmatched": unmatched if name == "derived" and first else [],
                    **_environment(),
                }
            )
    return rows


def _warp_only_leaves(model, names: list[str]) -> dict[str, np.ndarray]:
    """Warp's fields with no C counterpart, every array leaf of each."""
    leaves = {}
    for name in names:
        name = name.split(" ")[0]
        obj = model.opt._impl if name.startswith("opt.") else model._impl
        if not hasattr(obj, name.removeprefix("opt.")):
            obj = model  # a public mjx field absent from MjModel
        value = getattr(obj, name.removeprefix("opt."), None)
        for path, leaf in jax.tree_util.tree_flatten_with_path(value)[0]:
            array = _as_array(leaf)
            if array is not None:
                leaves[name + jax.tree_util.keystr(path)] = array
    return leaves


def main() -> None:
    from metaworld import env_dict

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tasks", nargs="+", default=sorted(env_dict.ALL_V3_ENVIRONMENTS)
    )
    parser.add_argument("--resets", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    arguments = parser.parse_args()
    commit = committed()  # before the run: a refusal costs nothing
    for task in arguments.tasks:
        for row in diff_task(task, arguments.resets, arguments.seed):
            row["commit"] = commit
            found = [d for d in row["differences"] if d["class"] == "undocumented"]
            print(
                f"{task:28s} {row['comparison']:8s} reset {row['reset']}"
                f"  fields {row['fields_compared']}  reset gap {row['reset_gap_max']:.1e}"
                f"  undocumented {len(found)}: "
                + ", ".join(
                    f"{d['field']}[{d.get('entries', '')}] {d['note']}" for d in found
                ),
                flush=True,
            )
            if arguments.out:
                with open(arguments.out, "a") as handle:
                    handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

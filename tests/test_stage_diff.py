"""tools/stage_diff.py: C MuJoCo's pipeline stage by stage against MuJoCo Warp.

Contract (from the tool's docstring and docs/differences.md): run in order,
the C stages are mj_step; the package's model is the environments' (their
patches to MuJoCo Warp, their margins), which is Meta-World's but for native
CCD off and 6 solver iterations; contacts are matched as sets of geom pairs
and positions, whatever their order; and given C's inputs, Warp's stages
without contacts or constraints depart from C's by no more than the tool's
threshold (ten times C's own change when the state moves by 2**-20, plus
1e-5 of the field's scale). The full sweep over the 50 tasks is the tool
itself.
"""

import types

import mujoco
import numpy as np
import pytest

from metaworld_mjx.env_dict import ENV_CLS_MAP
from stage_diff import (
    STAGES,
    c_model,
    match_contacts,
    metaworld_states,
    port_model,
    stage_diff,
    state_data,
    warp_modules,
)


def test_c_stages_in_order_are_mj_step():
    """Catches a reference pipeline that skips, repeats or reorders a C stage
    (mj_island, mj_projectConstraint, the factorisation): every diff would
    then blame Warp for the tool's own reference."""
    model, samples = next(metaworld_states("push-v3", 1, 60, 10, seed=0))
    for sample in samples:
        staged, stepped = (
            state_data(model, sample["state"]),
            state_data(model, sample["state"]),
        )
        for stage in STAGES:
            for call in stage.c:
                call(model, staged)
        mujoco.mj_step(model, stepped)
        np.testing.assert_array_equal(staged.qpos, stepped.qpos)
        np.testing.assert_array_equal(staged.qvel, stepped.qvel)


#: MuJoCo 4 records resolved asset paths (and _sizes counts their characters):
#: the package loads its own copies of Meta-World's assets, elsewhere on disk.
PATH_FIELDS = {
    "_sizes",
    "mesh_pathadr",
    "tex_pathadr",
    "hfield_pathadr",
    "skin_pathadr",
}


def _differing(a, b) -> set[str]:
    return {
        name
        for name in dir(a)
        if name not in PATH_FIELDS
        and isinstance(getattr(a, name), np.ndarray)
        and not np.array_equal(getattr(a, name), getattr(b, name))
    }


def test_package_model_is_metaworlds_but_for_the_documented_changes():
    """Catches a body or site that Meta-World's reset moves (peg-insert-side's
    box and goal) left where the file puts it: its contacts would be blamed
    on Warp."""
    model, _ = next(metaworld_states("peg-insert-side-v3", 1, 1, 1, seed=0))
    port = port_model(model, ENV_CLS_MAP["peg-insert-side-v3"].xml_path.fget(None))
    assert _differing(model, port) == set()
    assert (port.opt.iterations, port.opt.ls_iterations) == (6, 6)
    assert port.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD


def test_package_model_is_the_environments():
    """Catches the tool loading another model than the environments run: it
    zeroed Meta-World's 1 mm gripper margins after the environments began to
    keep them, so every pad contact within a margin was missing on both C's
    and Warp's side of the same-model comparison; and Warp's put_model must
    take the kept margins in the tool's process (the margin patch held)."""
    model, _ = next(metaworld_states("push-v3", 1, 1, 1, seed=0))
    env = ENV_CLS_MAP["push-v3"]()
    port = port_model(model, ENV_CLS_MAP["push-v3"].xml_path.fget(None))
    # The reset's placements are Meta-World's in the tool, the file's in a new env.
    assert _differing(env.mj_model, port) <= {"body_pos", "site_pos"}
    assert port.geom_margin.any()
    warp_modules("cpu").io.put_model(port)


def contacts(*listed, excluded=()):
    """A stand-in for MjData's contacts: (geom pair, position) per contact,
    and the indices C excludes (in a gap: no constraint rows)."""
    exclude = np.array([int(i in excluded) for i in range(len(listed))])
    return types.SimpleNamespace(
        ncon=len(listed),
        contact=types.SimpleNamespace(
            geom=np.array([g for g, _ in listed]),
            pos=np.array([p for _, p in listed], float),
            exclude=exclude,
        ),
    )


def test_contacts_match_by_pair_and_position_not_by_index():
    """Catches matching by index or by ordered pair: the same contacts listed
    in another order, a pair's geoms swapped, would count as departures."""
    a, b, c = (0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.5, 0.5, 0.0)
    ref = contacts(((1, 2), a), ((1, 2), b), ((3, 4), c))
    other = contacts(((4, 3), c), ((2, 1), b), ((2, 1), a))
    assert match_contacts(ref, other) == ({0: 2, 1: 1, 2: 0}, {})
    assert match_contacts(ref, contacts(((2, 1), b))) == (
        {1: 0},
        {(1, 2): (2, 1), (3, 4): (1, 0)},
    )


def test_contacts_c_excludes_are_not_departures():
    """Catches counting C's excluded contacts (a puck at exactly zero depth on
    plate-slide's table: listed, but no rows), which Warp never writes."""
    a, b = (0.0, 0.0, 0.0), (0.04, 0.0, 0.0)
    ref = contacts(((1, 2), a), ((1, 2), b), excluded=(1,))
    assert match_contacts(ref, contacts(((1, 2), a))) == ({0: 0}, {})


def departures(task, steps, every):
    W = warp_modules("cpu")
    model, samples = next(metaworld_states(task, 1, steps, every, seed=0))
    port = port_model(model, ENV_CLS_MAP[task].xml_path.fget(None))
    models = {"metaworld": c_model(model), "same-model": c_model(port)}
    rng = np.random.default_rng(0)
    return [
        stage_diff(models, W, port, W.io.put_model(port), s["state"], rng)
        for s in samples
    ]


@pytest.fixture(scope="module")
def push_departures():
    return departures("push-v3", 100, 25)


def test_warps_solver_reaches_cs_optimum_from_cs_rows():
    """Catches a mis-numbered isolated input: dropping C's excluded contacts
    without renumbering the rows' contact ids made Warp's solver read another
    contact's friction on plate-slide-v3 (Newton's objective 7e6 above C's)."""
    for found in departures("plate-slide-v3", 200, 10):
        assert not [d for d in found["isolated"] if d and d["stage"] == "solver"]


def test_stages_without_contacts_agree_given_cs_inputs(push_departures):
    """Catches a Warp stage mapped to the wrong C stage, a field read back
    from the wrong place, or a Warp model put from other numbers than C's:
    kinematics, inertia and the smooth dynamics would depart."""
    smooth = {
        "kinematics",
        "com_pos",
        "inertia",
        "transmission",
        "actuation",
        "acceleration",
        "integrate",
    }
    for departures in push_departures:
        assert not [d for d in departures["isolated"] if d and d["stage"] in smooth]

"""tools/stage_diff.py: C MuJoCo's pipeline stage by stage against MuJoCo Warp.

Contract (from the tool's docstring and docs/differences.md): run in order,
the C stages are mj_step; the package's model is Meta-World's but for the
zeroed margins, native CCD off and 6 solver iterations; contacts are matched
as sets of geom pairs and positions, whatever their order; given C's inputs,
Warp's stages without contacts or constraints agree with C's to float32; and
Meta-World's 1 mm gripper margins give contacts that Warp, without margins,
does not have. The full sweep over the 50 tasks is the tool itself.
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
        staged, stepped = state_data(model, sample["state"]), state_data(model, sample["state"])
        for stage in STAGES:
            for call in stage.c:
                call(model, staged)
        mujoco.mj_step(model, stepped)
        np.testing.assert_array_equal(staged.qpos, stepped.qpos)
        np.testing.assert_array_equal(staged.qvel, stepped.qvel)


def test_package_model_is_metaworlds_but_for_the_documented_changes():
    """Catches a body or site that Meta-World's reset moves (peg-insert-side's
    box and goal) left where the file puts it: its contacts would be blamed
    on Warp."""
    model, _ = next(metaworld_states("peg-insert-side-v3", 1, 1, 1, seed=0))
    port = port_model(model, ENV_CLS_MAP["peg-insert-side-v3"].xml_path.fget(None))
    differing = {
        name for name in dir(model)
        if isinstance(getattr(model, name), np.ndarray)
        and not np.array_equal(getattr(model, name), getattr(port, name))
    }
    assert differing == {"geom_margin"}
    assert not port.geom_margin.any()
    assert (port.opt.iterations, port.opt.ls_iterations) == (6, 6)
    assert port.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD


def contacts(*listed, excluded=()):
    """A stand-in for MjData's contacts: (geom pair, position) per contact,
    and the indices C excludes (in a gap: no constraint rows)."""
    exclude = np.array([int(i in excluded) for i in range(len(listed))])
    return types.SimpleNamespace(ncon=len(listed), contact=types.SimpleNamespace(
        geom=np.array([g for g, _ in listed]), pos=np.array([p for _, p in listed], float),
        exclude=exclude))


def test_contacts_match_by_pair_and_position_not_by_index():
    """Catches matching by index or by ordered pair: the same contacts listed
    in another order, a pair's geoms swapped, would count as departures."""
    a, b, c = (0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.5, 0.5, 0.0)
    ref = contacts(((1, 2), a), ((1, 2), b), ((3, 4), c))
    other = contacts(((4, 3), c), ((2, 1), b), ((2, 1), a))
    assert match_contacts(ref, other) == ({0: 2, 1: 1, 2: 0}, {})
    assert match_contacts(ref, contacts(((2, 1), b))) == ({1: 0}, {(1, 2): (2, 1), (3, 4): (1, 0)})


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
    return [stage_diff(models, W, port, W.io.put_model(port), s["state"], rng) for s in samples]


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
    smooth = {"kinematics", "com_pos", "inertia", "transmission", "actuation",
              "acceleration", "integrate"}
    for departures in push_departures:
        assert not [d for d in departures["isolated"] if d and d["stage"] in smooth]


def test_metaworlds_pad_margins_give_contacts_warp_has_not(push_departures):
    """Catches comparing Warp to the package's model where the oracle is
    Meta-World's: holding the puck, Meta-World's 1 mm pad margins keep pad
    contacts that Warp, with margins zeroed, does not find."""
    counts = [d for departures in push_departures for d in departures["metaworld"]
              if d and d["stage"] == "collision" and "count" in d]
    assert any("pad" in d["object"] and d["count"][0] > d["count"][1] for d in counts)

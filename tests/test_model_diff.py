"""The port's MuJoCo model is Meta-World's but for the documented changes.

Contract (docs/differences.md, tools/model_diff.py): after Meta-World's
benchmark reset and the port's reset from the same reset vector, every field
of Meta-World's ``env.model`` equals the port's, in its loaded ``MjModel``
exactly and in the episode's ``mjx.Model`` to float32 rounding, except the
changes docs/differences.md lists (``model_diff.DOCUMENTED``). The first tests
check the comparator itself on planted changes, since it is the oracle of the
others.
"""

import numpy as np
import pytest
from metaworld.env_dict import ALL_V3_ENVIRONMENTS

from model_diff import (
    c_fields,
    compare,
    diff_task,
    metaworld_models,
    site_note,
)

TASK = "pick-place-v3"


@pytest.fixture(scope="module")
def reference():
    _, [(_, model)] = metaworld_models(TASK, resets=1, seed=0)
    return model, c_fields(model)


def _float32(fields: dict) -> dict:
    return {
        k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in fields.items()
    }


def _undocumented(differences: list[dict]) -> list[dict]:
    return [d for d in differences if d["class"] == "undocumented"]


def test_float32_rounding_alone_is_not_a_difference(reference):
    """A tolerance tighter than float32 rounding would flag every float field
    and bury a real change among hundreds."""
    model, fields = reference
    assert compare(fields, _float32(fields), model, {}, loaded=False) == []


def test_a_planted_change_is_reported_with_its_object(reference):
    """A field skipped or compared loosely would hide a changed friction
    (a contact parameter) or a changed collision mask (an integer)."""
    model, fields = reference
    port = _float32(fields)
    geom = int(np.flatnonzero(fields["geom_margin"] > 0)[0])
    port["geom_friction"] = port["geom_friction"].copy()
    port["geom_friction"][geom, 0] *= 1.001  # 1e-3 relative: far above float32
    port["geom_contype"] = port["geom_contype"].copy()
    port["geom_contype"][geom] += 2
    found = {
        d["field"]: d for d in _undocumented(compare(fields, port, model, {}, False))
    }
    assert set(found) == {"geom_friction", "geom_contype"}
    assert found["geom_friction"]["indices"] == [[geom, 0]]
    assert found["geom_friction"]["names"] == [model.geom(geom).name]
    assert found["geom_contype"]["entries"] == 1


def test_a_documented_change_is_recognised_only_at_its_value(reference):
    """The documented change must be recognised as such, and only when the
    port's value is the one the documentation gives (6 solver iterations)."""
    model, fields = reference
    port = _float32(fields)
    port["opt.iterations"] = np.full_like(port["opt.iterations"], 6)
    [iterations] = compare(fields, port, model, {}, loaded=False)
    assert (iterations["field"], iterations["class"]) == (
        "opt.iterations",
        "documented",
    )
    port["opt.iterations"] = np.full_like(port["opt.iterations"], 7)
    [other] = compare(fields, port, model, {}, loaded=False)
    assert other["class"] == "undocumented"


def test_zeroed_margins_are_undocumented(reference):
    """Catches the port zeroing Meta-World's 1 mm gripper margins again, as
    it did on MuJoCo 3.10 before warp_margins (MuJoCo Warp 4.1 takes them)."""
    model, fields = reference
    port = _float32(fields)
    port["geom_margin"] = np.zeros_like(port["geom_margin"])
    [margins] = compare(fields, port, model, {}, loaded=False)
    assert (margins["field"], margins["class"]) == ("geom_margin", "undocumented")


def test_a_physics_field_the_port_drops_is_reported(reference):
    """MuJoCo Warp ignores what its model does not carry: a non-zero damping
    missing from it is a silent change of dynamics; a missing rendering field
    is not."""
    model, fields = reference
    assert np.any(fields["dof_damping"] != 0)
    port = _float32(fields)
    del port["dof_damping"], port["vis.global_.fovy"]
    classes = {d["field"]: d["class"] for d in compare(fields, port, model, {}, False)}
    assert classes == {"dof_damping": "undocumented", "vis.global_.fovy": "absent"}


def test_only_sites_c_ignores_are_documented_as_rendering_only(reference):
    """A goal site moved on a site C reads (a body-offset site) shifts what
    users and renders see and must stay undocumented; only a same-frame site,
    whose site_pos C never reads, is excused."""
    model, _ = reference
    frame = {
        model.site(i).name: int(model.site_sameframe[i]) for i in range(model.nsite)
    }
    excused = next(n for n, f in frame.items() if f in (1, 2))
    read = next(n for n, f in frame.items() if f not in (1, 2))
    assert site_note(TASK, model, [excused]) is not None
    assert site_note(TASK, model, [read]) is None
    assert site_note(TASK, model, [excused, read]) is None


def _assert_only_documented(task: str, resets: int) -> None:
    rows = diff_task(task, resets=resets, seed=0)
    found = [
        (row["comparison"], row["reset"], d["field"], d.get("names"), d["note"])
        for row in rows
        for d in _undocumented(row["differences"])
    ]
    assert found == [], found
    assert max(row["reset_gap_max"] for row in rows) < 1e-6


@pytest.mark.parametrize("task", ["pick-place-v3", "coffee-push-v3", "lever-pull-v3"])
def test_only_documented_differences(task):
    """A model change nobody documented: the zeroed gripper margins before
    they were listed, a body the port moves at reset where Meta-World does not
    (the cabinet), a site placed from a placeholder value."""
    _assert_only_documented(task, resets=2)


@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(ALL_V3_ENVIRONMENTS))
def test_only_documented_differences_all_tasks(task):
    """As above, over all 50 tasks and three reset vectors."""
    _assert_only_documented(task, resets=3)

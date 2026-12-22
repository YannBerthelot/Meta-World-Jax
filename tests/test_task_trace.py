"""The port's task code gives Meta-World's observation, reward and success
from the same physical state (``tools/task_trace.py``).

The oracle is Meta-World 3.1.2's own task code, reading C MuJoCo's state;
the port's code reads the same arrays in float64. The bugs this catches are
the porting slips a physics check cannot separate from float32 drift: a
success radius, a tolerance's bounds or margin, the reward's bonus branch,
the order of the observation. Tolerances (tools/task_trace.py): values
within 1e-4, the observation within 1e-5 (the port's float32 constants and
quaternions give 6e-8), edges within 1 micrometre.
"""

import numpy as np
import pytest

from task_trace import (
    FLAGS,
    TERMS,
    compare_sources,
    find_edges,
    finished_tasks,
    trace_draws,
    trace_resets,
    trace_task,
)

TASKS = ["pick-place-v3", "drawer-open-v3"]


def _small(task, port=None):
    return trace_task(task, episodes=1, steps=100, every=25, grid=9, seed=0, port=port)


@pytest.mark.parametrize("task", TASKS)
def test_reward_success_and_observation_match_metaworld_from_the_same_states(task):
    """A free object (pick-place: grasp, lift, place) and a joint (drawer):
    every state, and both sides of every threshold the states cross."""
    row = _small(task)
    assert row["edges_metaworld"] > 0, "the states should cross a threshold"
    assert row["brackets_dropped"] == 0, row["brackets"]
    assert row["n_disagreements"] == 0, row["disagreements"][:3]
    assert row["n_unmatched_edges"] == 0, row["unmatched_edges"][:3]
    assert row["gaps"]["obs"] < 1e-5
    assert max(row["gaps"][k] for k in ("reward",) + TERMS) < 1e-4


# A reward with 8 jumps of 1 on one segment, none at a dyadic point.
STEPS = (np.arange(8) + 0.3) / 8


def _staircase(points):
    return [
        dict.fromkeys(FLAGS, 0.0) | {"reward": float(np.sum(STEPS < lam))}
        for _, lam in points
    ]


def test_bisection_counts_the_brackets_its_cap_drops():
    """The cap on brackets bisected at once dropped edges silently (sweep-into:
    354 edges found at 2048, 462 at 16384): all 8 jumps are found without it,
    and with room for 4 the 4 dropped brackets are counted."""
    points = [(0, 0.0), (0, 1.0)]
    edges, count = find_edges(_staircase, points, _staircase(points))
    np.testing.assert_allclose([lam for _, _, lam in edges], STEPS, atol=1e-9)
    assert count == {"peak": 8, "dropped": 0}
    edges, count = find_edges(_staircase, points, _staircase(points), cap=4)
    assert len(edges) == 4 and count == {"peak": 8, "dropped": 4}


def test_a_restarted_run_skips_finished_tasks_and_drops_a_cut_row(tmp_path):
    """A job restarted by labd must neither redo a finished task nor append
    after half a row (one unreadable line spoils the whole file)."""
    out = tmp_path / "rows.jsonl"
    out.write_text('{"task": "reach-v3"}\n{"task": "push-v3", "gaps": {"ob')
    assert finished_tasks(str(out)) == {"reach-v3"}
    assert out.read_text() == '{"task": "reach-v3"}\n'
    assert finished_tasks(str(tmp_path / "none.jsonl")) == set()


def test_a_success_radius_one_millimetre_off_is_found():
    """The check itself: a port whose pick-place success radius is 0.069
    instead of Meta-World's 0.07 must show success edges 1 mm apart."""
    from task_trace import port_env

    class Planted(type(port_env("pick-place-v3"))):
        def compute_reward(self, data, action, info):
            reward, metrics = super().compute_reward(data, action, info)
            metrics = dict(metrics, success=(metrics["obj_to_target"] <= 0.069) * 1.0)
            return reward, metrics

    row = _small("pick-place-v3", port=Planted(port_env("pick-place-v3").config))
    channels = {e["channel"] for e in row["unmatched_edges"]}
    assert "success" in channels, row["unmatched_edges"][:3]


def test_the_source_scan_reads_float32_constants_and_their_arithmetic(monkeypatch):
    """The scan read only Python numbers: a threshold the port keeps as a
    jnp.float32 attribute, or computes from one (hammer: half the handle's
    length), was never compared, so a wrong one went unseen. A float32 copy of
    Meta-World's value is the same threshold; a handle 1 cm long is not."""
    import jax.numpy as jnp

    from task_trace import metaworld_env, port_env

    port = port_env("hammer-v3")
    monkeypatch.setattr(type(port), "HAMMER_HANDLE_LENGTH", jnp.float32(0.14))
    same = compare_sources(metaworld_env("hammer-v3", 0), port)
    assert "< 0.07" not in same["comparisons_only_port"], same
    monkeypatch.setattr(type(port), "HAMMER_HANDLE_LENGTH", jnp.float32(0.15))
    off = compare_sources(metaworld_env("hammer-v3", 0), port)
    assert "< 0.075" in off["comparisons_only_port"], off
    assert "< 0.07" in off["comparisons_only_metaworld"], off


def _reset_logic_gaps(task, n):
    """Gaps between the port's reset and Meta-World's in the values the port
    computes from the reset vector (goal, initial positions, the margins
    kept in info), leaving out the observation and init_tcp, which come out
    of the hand's settling (physics: up to 2e-3, docs/checks.md)."""
    gaps = trace_resets(task, n, seed=0)["reset_gaps"]
    return {k: v for k, v in gaps.items() if k not in ("obs", "init_tcp")}


@pytest.mark.parametrize("task", ["button-press-topdown-v3", "dial-turn-v3"])
def test_reset_places_metaworlds_goal_and_initial_values(task):
    """A goal read from a site after the reset (button-press-topdown) and a
    push point offset from the dial (dial-turn): a wrong slice of the reset
    vector or offset would move them by centimetres; float32 rounds 1e-7."""
    gaps = _reset_logic_gaps(task, 4)
    assert None not in gaps.values(), gaps
    assert max(gaps.values()) < 1e-5, gaps


def test_reset_draws_follow_metaworlds_distribution_and_rejection():
    """sweep-into's rejection loop (puck at least 15 cm from the goal): a port
    draw Meta-World would redraw is one it never produces; bounds exact to
    float32; KS at 400 draws a side tells a range off by a tenth."""
    out = trace_draws("sweep-into-v3", 400, seed=0)
    assert out["port_draws_metaworld_rejects"][0] == 0
    assert out["bounds_gap"] < 1e-6
    assert min(out["ks_p_min"], out["xy_dist_ks_p"]) > 1e-3


@pytest.mark.slow
def test_all_fifty_tasks_match_metaworld_from_the_same_states():
    from metaworld_mjx import ENV_CLS_MAP

    failures = {}
    for task in sorted(ENV_CLS_MAP):
        row = trace_task(task, episodes=1, steps=300, every=25, grid=9, seed=1)
        if row["n_disagreements"] or row["n_unmatched_edges"]:
            failures[task] = (row["disagreements"][:2], row["unmatched_edges"][:2])
        gaps = _reset_logic_gaps(task, 4)
        if None in gaps.values() or max(gaps.values()) > 1e-5:
            failures[task] = gaps
    assert not failures, failures

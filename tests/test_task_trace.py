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

import pytest

from task_trace import TERMS, trace_task

TASKS = ["pick-place-v3", "drawer-open-v3"]


def _small(task, port=None):
    return trace_task(task, episodes=1, steps=100, every=25, grid=9, seed=0, port=port)


@pytest.mark.parametrize("task", TASKS)
def test_reward_success_and_observation_match_metaworld_from_the_same_states(task):
    """A free object (pick-place: grasp, lift, place) and a joint (drawer):
    every state, and both sides of every threshold the states cross."""
    row = _small(task)
    assert row["edges_metaworld"] > 0, "the states should cross a threshold"
    assert row["n_disagreements"] == 0, row["disagreements"][:3]
    assert row["n_unmatched_edges"] == 0, row["unmatched_edges"][:3]
    assert row["gaps"]["obs"] < 1e-5
    assert max(row["gaps"][k] for k in ("reward",) + TERMS) < 1e-4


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


@pytest.mark.slow
def test_all_fifty_tasks_match_metaworld_from_the_same_states():
    from metaworld_mjx import ENV_CLS_MAP

    failures = {}
    for task in sorted(ENV_CLS_MAP):
        row = trace_task(task, episodes=2, steps=300, every=25, grid=13, seed=1)
        if row["n_disagreements"] or row["n_unmatched_edges"]:
            failures[task] = (row["disagreements"][:2], row["unmatched_edges"][:2])
    assert not failures, failures

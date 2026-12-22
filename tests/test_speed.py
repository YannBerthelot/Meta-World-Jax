"""tools/speed.py reads the cores a run may use from Linux's CPU lists (the
process's affinity, each thread's SMT siblings); the async side's process cap
and every row's core count come from them. Its runs refuse --steps that cut
an episode, and --resume skips only the rows --out holds for the same ROW
fields (tests/test_checkout.py: the commit they record).

Contract (Linux's cpu-list format, Documentation/admin-guide/cputopology):
comma-separated CPU numbers and inclusive ranges "a-b", a trailing newline
allowed.
"""

import json

import pytest

from speed import ROW, cpu_ids, measured, row_key, whole_episodes


@pytest.mark.parametrize(
    ("listing", "ids"),
    [
        ("5\n", {5}),
        ("0-2", {0, 1, 2}),  # a range read as its two ends would count 2 cores, not 3
        ("3,99", {3, 99}),  # a core and its SMT sibling: one physical core
        ("0-1,96-97\n", {0, 1, 96, 97}),
    ],
)
def test_cpu_lists_expand_ranges_and_single_cpus(listing, ids):
    assert cpu_ids(listing) == ids


# Contract (speed.py's docstring): --steps is a whole number of Meta-World's
# 500-step episodes, so both sides reset once per 500 steps as in training.
@pytest.mark.parametrize("steps", [100, 750, 0])
def test_steps_that_cut_an_episode_are_refused(steps):
    # Bug caught: a 100-step pilot that reset metaworld-mjx every 100 steps
    # (five times training's resets) while Meta-World never reset.
    with pytest.raises(SystemExit):
        whole_episodes(steps)


def test_whole_episodes_are_counted():
    assert whole_episodes(1000) == 2


def test_resume_skips_only_the_rows_this_commit_measured(tmp_path):
    # Bug caught: a resumed run counting rows of another commit, batch size or
    # patch variant or determinism mode as measured, leaving the plan's table
    # with old code's rates or an A/B with one arm's row standing in for the other's.
    row = dict(
        zip(ROW, ("abc", "metaworld-mjx", "reach-v3", 256, 1000, 3, 0, "", False))
    )
    out = tmp_path / "speed.jsonl"
    out.write_text(json.dumps({**row, "steps_per_second": 1.0}) + "\n")
    held = measured(str(out))
    assert row_key(row) in held
    assert row_key({**row, "commit": "def"}) not in held
    assert row_key({**row, "n_envs": 1024}) not in held
    assert row_key({**row, "without": "flush"}) not in held
    assert row_key({**row, "deterministic": True}) not in held
    assert measured(str(tmp_path / "none.jsonl")) == set()

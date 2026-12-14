"""tools/speed.py reads the cores a run may use from Linux's CPU lists (the
process's affinity, each thread's SMT siblings); the async side's process cap
and every row's core count come from them. Its runs refuse --steps that cut
an episode and a checkout whose files differ from the commit they record.

Contract (Linux's cpu-list format, Documentation/admin-guide/cputopology):
comma-separated CPU numbers and inclusive ranges "a-b", a trailing newline
allowed.
"""

import json
import subprocess

import pytest

from speed import ROW, committed, cpu_ids, measured, whole_episodes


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


def git(folder, *arguments):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *identity, *arguments], cwd=folder, check=True)


@pytest.fixture
def checkout(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "tool.py").write_text("x = 1\n")
    git(tmp_path, "add", "tool.py")
    git(tmp_path, "commit", "-q", "-m", "one")
    return tmp_path


def test_a_clean_checkout_records_its_head(checkout):
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert head.startswith(committed(checkout))


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("new_tool.py", "y = 2\n"),  # untracked: git describe --dirty misses it
        ("tool.py", "x = 2\n"),  # a tracked file edited
    ],
)
def test_a_run_from_uncommitted_code_is_refused(checkout, path, text):
    # Bug caught: rows recorded commit d5a1bf8 while the tools that wrote them
    # (train_cost.py, playground.py) were untracked files that commit lacks.
    (checkout / path).write_text(text)
    with pytest.raises(SystemExit):
        committed(checkout)


def test_resume_skips_only_the_rows_this_commit_measured(tmp_path):
    # Bug caught: a resumed run counting rows of another commit (or another
    # batch size) as measured, leaving the plan's table with old code's rates.
    row = dict(zip(ROW, ("abc", "metaworld-mjx", "reach-v3", 256, 1000, 3, 0)))
    out = tmp_path / "speed.jsonl"
    out.write_text(json.dumps({**row, "steps_per_second": 1.0}) + "\n")
    held = measured(str(out))
    assert ("abc", "metaworld-mjx", "reach-v3", 256, 1000, 3, 0) in held
    assert ("def", "metaworld-mjx", "reach-v3", 256, 1000, 3, 0) not in held
    assert ("abc", "metaworld-mjx", "reach-v3", 1024, 1000, 3, 0) not in held
    assert measured(str(tmp_path / "none.jsonl")) == set()

"""tools/speed.py reads the cores a run may use from Linux's CPU lists (the
process's affinity, each thread's SMT siblings); the async side's process cap
and every row's core count come from them.

Contract (Linux's cpu-list format, Documentation/admin-guide/cputopology):
comma-separated CPU numbers and inclusive ranges "a-b", a trailing newline
allowed.
"""

import pytest

from speed import cpu_ids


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

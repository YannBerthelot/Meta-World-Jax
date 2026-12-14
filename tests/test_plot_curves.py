"""The final-return table's verdict against the +-5% margin.

Contract (tools/plot_curves.py's docstring): the final return is the mean of
a seed's last 10 evaluations; the difference is in percent of Meta-World's
mean, with a 90% interval (Welch's standard error, z = 1.645); "within" when
the interval lies inside +-5%, "outside" when beyond it, else "undecided".
Expected values are worked by hand below.
"""

import pytest

from plot_curves import return_table, seeds_needed

# Seeds' final returns 98, 100, 100, 102: mean 100, variance 8/3. Two sides of
# 4 such seeds have a standard error of sqrt(2 * 8/3 / 4) = 1.155, so the
# 90% interval is the shift +- 1.9 (percent, the base being 100).
REFERENCE = [98, 100, 100, 102]


def rows(side: str, finals: list[float]) -> list[dict]:
    return [
        {
            "task": "reach-v3",
            "side": side,
            "steps": list(range(10)),
            "returns": [x] * 10,
        }
        for x in finals
    ]


@pytest.mark.parametrize(
    ("shift", "verdict", "interval"),
    [
        (0, "within", "+0.0% (-1.9% to +1.9%)"),
        (4, "undecided", "+4.0% (+2.1% to +5.9%)"),
        (10, "outside", "+10.0% (+8.1% to +11.9%)"),
    ],
)
def test_the_verdict_compares_the_90_percent_interval_with_the_margin(
    shift, verdict, interval
):
    runs = {
        "reach-v3": {
            "metaworld": rows("metaworld", REFERENCE),
            "metaworld-mjx": rows("metaworld-mjx", [x + shift for x in REFERENCE]),
        }
    }
    line = return_table(runs).splitlines()[-1]
    assert f"| {interval} | {verdict} |" in line


def test_seeds_needed_measures_both_spreads_against_metaworlds_mean():
    """Catches the base of the coefficients of variation: the margin is a
    share of Meta-World's mean, so both spreads are too. Seeds' finals 80,
    100, 100, 120 have sd sqrt(800 / 3) = 16.33: cv 0.1633 a side over
    Meta-World's mean of 100, and n = (1.68 sqrt(2) 0.1633 / 0.05)^2 = 60.2,
    61 seeds. Over each side's own mean (110 for ours) it would be 55.0."""
    assert seeds_needed([80, 100, 100, 120], [90, 110, 110, 130]) == 61


def test_seeds_needed_is_at_least_two_for_a_spread_to_be_measured():
    # n = (1.68 sqrt(2) sqrt(8/3) / 100 / 0.05)^2 = 0.6: a spread needs 2.
    assert seeds_needed(REFERENCE, REFERENCE) == 2

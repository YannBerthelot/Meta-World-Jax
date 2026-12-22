"""The final-return table's IQM, its 95% bootstrap interval and verdict, and
the power the seeds are sized by.

Contract (tools/plot_curves.py's docstring, the owner's rule): summaries over
seeds are interquartile means, int(n / 4) seeds cut from each end
(scipy.stats.trim_mean(x, 0.25)); the return's difference is IQM(ours) /
IQM(Meta-World) - 1 with a 95% percentile bootstrap interval, each side
resampled on its own; "within" when the interval lies inside +-5%,
"outside" when beyond it, else "undecided"; the power is the chance of
"within" when both sides are the same. Expected values come from scipy, from
hand-worked resamples and from the IQM's asymptotic normal theory.
"""

import math

import numpy as np
import pytest
from scipy import stats

import plot_curves
from plot_curves import iqm, power, return_table, seeds_for_power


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


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8, 11])
def test_iqm_is_scipys_quarter_trimmed_mean(n):
    values = np.random.default_rng(n).exponential(size=n)
    np.testing.assert_allclose(iqm(values), stats.trim_mean(values, 0.25))


def test_iqm_ignores_a_seed_that_failed():
    """Catches a mean over seeds: 1, 2, 3, 4 and an outlier of 100 have an
    IQM of 3 (the middle three of five), a mean of 22."""
    assert iqm([2, 100, 3, 1, 4]) == 3


@pytest.mark.parametrize(
    ("ours", "verdict", "interval"),
    [
        # Every seed alike on both sides: every resample gives the same ratio.
        ([100] * 4, "within", "+0.0% (+0.0% to +0.0%)"),
        ([104] * 4, "within", "+4.0% (+4.0% to +4.0%)"),
        ([110] * 4, "outside", "+10.0% (+10.0% to +10.0%)"),
        # A resample of 90, 90, 110, 110 has an IQM of 90 with chance 5/16
        # (three 90s or more), of 110 alike: the interval is -10% to +10%.
        ([90, 90, 110, 110], "undecided", "+0.0% (-10.0% to +10.0%)"),
    ],
)
def test_the_verdict_compares_the_95_percent_interval_with_the_margin(
    ours, verdict, interval
):
    runs = {"reach-v3": {"metaworld": rows("metaworld", [100] * 4),
                         "metaworld-mjx": rows("metaworld-mjx", ours)}}  # fmt: skip
    line = return_table(runs, np.random.default_rng(0), most=4).splitlines()[-1]
    assert f"| {interval} | {verdict} |" in line


def asymptotic_power(seeds: int, cv: float) -> float:
    """Normal theory: the quarter-trimmed mean of a normal law has variance
    sigma^2 / (0.84 n) (asymptotic efficiency 0.84), so the difference of two
    sides has a standard error se = cv sqrt(2 / (0.84 n)), and a 95% interval
    around an unbiased estimate lies within +-M with chance 2 Phi(M / se -
    1.96) - 1."""
    se = cv * math.sqrt(2 / (0.84 * seeds))
    return 2 * stats.norm.cdf(plot_curves.MARGIN / se - 1.96) - 1


@pytest.mark.parametrize(("seeds", "cv"), [(26, 0.05), (12, 0.03)])
def test_the_simulated_power_follows_normal_theory(seeds, cv):
    """Catches a simulation judging by another rule than the table's: with a
    99% interval 26 seeds at cv 0.05 have a power of 0.53, not 0.82. The
    simulation must agree with the theory near 0.8. Tolerance: 200
    experiments have a standard error of 0.03, and small samples make the
    percentile interval a little narrow; 0.1 covers both."""
    simulated = power(seeds, cv, np.random.default_rng(0), experiments=200)
    assert simulated == pytest.approx(asymptotic_power(seeds, cv), abs=0.1)


def test_seeds_for_power_is_the_fewest_reaching_80_percent(monkeypatch):
    """Catches the old sizing, n with the 90% half-width equal to the margin:
    6 seeds at cv 0.05, a power of 0.02."""
    monkeypatch.setattr(plot_curves, "EXPERIMENTS", 200)
    needed, reached = seeds_for_power(0.05, 60, np.random.default_rng(0))
    # Normal theory puts 80% at 24 to 25 seeds a side at cv 0.05.
    assert 18 <= needed <= 32 and reached >= plot_curves.POWER
    assert power(needed - 1, 0.05, np.random.default_rng(1)) < reached


def test_seeds_for_power_stops_at_the_cap_and_says_so(monkeypatch):
    # At cv 0.2 normal theory asks for about 390 seeds a side.
    monkeypatch.setattr(plot_curves, "EXPERIMENTS", 100)
    needed, reached = seeds_for_power(0.2, 10, np.random.default_rng(0))
    assert needed == 10 and reached < plot_curves.POWER

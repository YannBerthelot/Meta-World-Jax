"""tools/report.py's margins, verdicts and return intervals for same-policy rows.

Contract (from the task's definitions, not from the code):
  - verdicts on a 90% interval of a difference: "equivalent" when the whole
    interval lies within +-margin (two one-sided tests at 5% each), else
    "different" when it excludes 0, else "no difference found";
  - success: those verdicts on the stored Newcombe interval, at the run's
    stored margin and at 5 points;
  - return: metaworld-mjx's mean minus Meta-World's, with a Welch 90%
    interval (Welch-Satterthwaite degrees of freedom) from the stored means,
    sds (ddof=1) and episodes, in percent of Meta-World's mean, verdict at
    +-5%; near 0 (under 1% of 10 reward a step times the steps) in return
    units with no margin;
  - episodes a side for +-5%: n = (1.645 * sqrt(cv_a^2 + cv_b^2) / 0.05)^2.

Expected values are worked by hand below. Student t quantiles come from the
published table (t_0.95 with 15 degrees of freedom = 1.753, three decimals),
so bounds built on them are good to 0.0005 * SE.
"""

import json
from pathlib import Path

import pytest

import report

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def side(mean, sd, episodes):
    return {
        "episodes": episodes,
        "successes": episodes,
        "success_rate": 1.0,
        "steps_to_success_median": 50.0,
        "steps_to_success_mean": 50.0,
        "return_mean": mean,
        "return_std": sd,
    }


def row(a, b, steps=500, ci=(-0.04, 0.04), margin=0.10):
    return {
        "task": "reach-v3",
        "config": "default",
        "steps": steps,
        "metaworld": side(*a),
        "mjx": side(*b),
        "success_diff_ci90": list(ci),
        "margin": margin,
        "verdict": "EQUIVALENT",
    }


def test_return_interval_is_welch_with_satterthwaite_degrees_of_freedom():
    """Catches a normal quantile (1.645 -> half 16.45) or pooled degrees of
    freedom (64 + 16 - 2 = 78, t = 1.665) in place of Welch's, and n in place
    of n - 1 in the degrees of freedom (16, t = 1.746)."""
    # Meta-World: 1000, sd 0, 64 episodes; metaworld-mjx: 1010, sd 40, 16.
    # SE^2 = 0 + 40^2 / 16 = 100, SE = 10; df = 100^2 / (100^2 / 15) = 15;
    # half = 1.753 * 10 = 17.53; interval 10 -+ 17.53 = [-7.53, 27.53],
    # over 1000 in percent: 1.0% (-0.753% to +2.753%).
    result = report.return_comparison(row((1000.0, 0.0, 64), (1010.0, 40.0, 16)))

    assert result["unit"] == "%"
    # 0.0005 (t table rounding) * 10 (SE) / 1000 * 100 = 0.0005 points.
    assert result["interval"] == pytest.approx((1.0, -0.753, 2.753), abs=6e-4)
    assert result["verdict"] == "equivalent"


def test_welch_with_two_spreads_and_unequal_episodes():
    """Catches degrees of freedom of min(n) - 1 (9, t = 1.833) in place of
    Welch-Satterthwaite's, which only shows when both sides vary."""
    # Meta-World: 1000, sd 100, 10 episodes; metaworld-mjx: 1100, sd 200, 20.
    # va = 100^2 / 10 = 1000, vb = 200^2 / 20 = 2000, SE = sqrt(3000) = 54.77;
    # df = 3000^2 / (1000^2 / 9 + 2000^2 / 19) = 9e6 / 321637 = 27.98,
    # t(0.95, 27.98) = 1.7012 (table, df 28: 1.7011); half = 93.18;
    # 100 -+ 93.18 = [6.82, 193.18], over 1000: 10% (0.682% to 19.318%).
    # With df 9 (t 1.833) the interval would be [-0.39%, 20.39%].
    result = report.return_comparison(row((1000.0, 100.0, 10), (1100.0, 200.0, 20)))

    assert result["interval"] == pytest.approx((10.0, 0.682, 19.318), abs=2e-3)


def test_near_zero_reads_metaworlds_mean_only():
    """Catches judging 'near 0' on metaworld-mjx's mean: the margin is a
    fraction of Meta-World's."""
    # 1% of 10 x 500 = 50. Meta-World 0 against 3000: near 0, in return units.
    assert (
        report.return_comparison(row((0.0, 0.0, 16), (3000.0, 100.0, 16)))["unit"]
        == "return"
    )
    # Meta-World 3000 against 0: not near 0, in percent (-100%).
    far = report.return_comparison(row((3000.0, 100.0, 16), (0.0, 0.0, 16)))
    assert far["unit"] == "%"
    assert far["interval"][0] == pytest.approx(-100.0)


def test_episodes_needed_needs_an_interval_and_two_episodes():
    """Catches '0 episodes' for a one-episode row (sd 0) and fewer than the
    two episodes a side a Welch interval needs."""
    assert (
        report.return_comparison(row((1000.0, 0.0, 1), (990.0, 0.0, 1)))[
            "episodes_needed"
        ]
        is None
    )
    # cv 1e-4 on both sides: the formula gives 0.0005; the floor is 2.
    assert (
        report.return_comparison(row((1000.0, 0.1, 64), (1000.0, 0.1, 64)))[
            "episodes_needed"
        ]
        == 2.0
    )


@pytest.mark.parametrize(
    "mjx, expected",
    [
        # SE = 10, half 17.53: 100 -+ 17.53 = [8.247%, 11.753%], excludes 0.
        ((1100.0, 40.0, 16), "different"),
        # SE^2 = 160^2 / 16 = 1600, SE = 40, half 70.12: 10 -+ 70.12 =
        # [-6.012%, +8.012%]: contains 0, wider than +-5%.
        ((1010.0, 160.0, 16), "no difference found"),
        # SE^2 = 8^2 / 16 = 4, SE = 2, half 3.506: 25 -+ 3.506 =
        # [2.149%, 2.851%]: excludes 0 but lies within +-5%.
        ((1025.0, 8.0, 16), "equivalent"),
    ],
)
def test_return_verdicts_at_five_percent(mjx, expected):
    """Catches a margin read as 5 return units or 0.05%, and "different"
    taking precedence over "equivalent" for a real difference smaller than
    the margin (the last case)."""
    result = report.return_comparison(row((1000.0, 0.0, 64), mjx))

    assert result["verdict"] == expected


def test_returns_near_zero_are_absolute_with_no_margin():
    """button-press-topdown-wall-v3's expert earns exactly 0 every episode on
    Meta-World (16 of 16 episodes, sd 0). Catches a division by a zero mean,
    a percentage of a near-zero mean, and an equivalence claimed without a
    margin."""
    both_zero = report.return_comparison(row((0.0, 0.0, 64), (0.0, 0.0, 64)))
    # metaworld-mjx 3, sd 4, 16 episodes: SE = 4 / 4 = 1, df = 15, half
    # 1.753: 3 -+ 1.753 = [1.247, 4.753] return units, excludes 0.
    shifted = report.return_comparison(row((0.0, 0.0, 64), (3.0, 4.0, 16)))

    assert both_zero["unit"] == "return"
    assert both_zero["interval"] == (0.0, 0.0, 0.0)
    assert both_zero["verdict"] == "no difference found"
    assert both_zero["episodes_needed"] is None
    assert shifted["unit"] == "return"
    assert shifted["interval"] == pytest.approx((3.0, 1.247, 4.753), abs=6e-4)
    assert shifted["verdict"] == "different"


@pytest.mark.parametrize(
    "mean, steps, unit",
    [
        # 1% of 10 a step over 500 steps is 50.
        (40.0, 500, "return"),
        (60.0, 500, "%"),
        # Over 100 steps it is 10.
        (40.0, 100, "%"),
    ],
)
def test_near_zero_is_one_percent_of_the_most_an_episode_can_earn(mean, steps, unit):
    """Catches a threshold fixed in return units instead of following the
    episode length the row ran."""
    result = report.return_comparison(
        row((mean, 5.0, 64), (mean, 5.0, 64), steps=steps)
    )

    assert result["unit"] == unit


def test_episodes_needed_for_five_percent():
    """Catches a z of 1.96, a margin of 5 instead of 0.05, and a missing
    square."""
    # cv 200 / 1000 = 0.2 and 150 / 1000 = 0.15; sqrt(0.04 + 0.0225) = 0.25;
    # 1.645 * 0.25 / 0.05 = 8.225; 8.225^2 = 67.650625.
    result = report.return_comparison(row((1000.0, 200.0, 64), (1000.0, 150.0, 64)))

    assert result["episodes_needed"] == pytest.approx(67.650625, rel=1e-12)


@pytest.mark.parametrize(
    "ci, margin, at_run, at_five",
    [
        # 64/64 on both sides: half-width z^2 / (n + z^2) = 2.706 / 66.706
        # = 0.0406, inside 5 points.
        ((-0.0406, 0.0406), 0.10, "equivalent", "equivalent"),
        # 63/64 on both sides, as door-open-v3 stored.
        ((-0.0528, 0.0528), 0.10, "equivalent", "no difference found"),
        # 57/64 against 60/64, as soccer-v3 stored.
        ((-0.0383, 0.1345), 0.10, "no difference found", "no difference found"),
        ((0.02, 0.15), 0.10, "different", "different"),
        # Excludes 0 but inside both margins.
        ((0.01, 0.04), 0.10, "equivalent", "equivalent"),
        # A run with --margin 0.2.
        ((-0.15, 0.15), 0.20, "equivalent", "no difference found"),
    ],
)
def test_success_verdicts_at_the_run_margin_and_five_points(
    ci, margin, at_run, at_five
):
    """Catches the run's stored margin ignored for a fixed 0.10, a 5-point
    margin read as 0.5, and "contains 0" sold as "equivalent"."""
    verdicts = report.success_verdicts(
        row((1.0, 0.0, 64), (1.0, 0.0, 64), ci=ci, margin=margin)
    )

    assert verdicts == (at_run, at_five)


@pytest.mark.parametrize("name", ["same-policy.jsonl", "same-policy-after-fixes.jsonl"])
def test_stored_rows_still_render(name):
    """Rows written before the margins existed (some without a commit) must
    still give a success line and a return line each. Catches a key the old
    rows lack, or a row dropped from either table."""
    with open(DATA / name) as lines:
        rows = [json.loads(line) for line in lines]

    text = report.same_policy(rows)

    for r in rows:
        key = f"| {r['task']} | {r['config']} |"
        repeats = sum(
            s["task"] == r["task"] and s["config"] == r["config"] for s in rows
        )
        assert text.count(key) == 2 * repeats


def test_near_zero_and_one_episode_rows_render():
    """A near-0 task and a one-episode smoke run (sd 0, no degrees of
    freedom) must render, the first in return units, the second with no
    interval. Catches a division by zero in either."""
    near_zero = row((0.0, 0.0, 64), (0.0, 0.0, 64))
    one_episode = row((1000.0, 0.0, 1), (990.0, 0.0, 1))
    one_episode["task"] = "push-v3"

    lines = report.same_policy([near_zero, one_episode]).splitlines()

    # Each task's last line is its return line (the return table comes second).
    near_zero_line = [line for line in lines if line.startswith("| reach-v3 |")][-1]
    one_episode_line = [line for line in lines if line.startswith("| push-v3 |")][-1]
    assert "absolute" in near_zero_line
    assert "| — |" in one_episode_line

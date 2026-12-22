"""Markdown tables from the checks' raw results in docs/data/.

    python tools/report.py docs/data/one-step-all.jsonl
    python tools/report.py docs/data/same-policy.jsonl docs/data/same-policy-after-fixes.jsonl
    python tools/report.py docs/data/drift-gpu.jsonl

Same-policy rows get three verdicts per interval, against margins fixed here
before any row is read: "equivalent" when the whole 90% interval of the
difference lies within +-margin (two one-sided tests at 5% each), "different"
when it excludes 0, "no difference found" when it contains 0 but is too wide.
An interval inside the margin that excludes 0 is still "equivalent": the
difference is real but smaller than the margin.
"""

from __future__ import annotations

import json
import math
import sys

from scipy import stats

#: Success rate: 5 points, beside the margin each run stored (--margin).
SUCCESS_MARGIN = 0.05
#: Mean return: 5% of Meta-World's mean.
RETURN_MARGIN = 0.05
#: The one-sided 5% normal quantile, for the episodes a margin needs.
Z_95 = 1.645
#: Meta-World's v3 rewards, in their default reward_function_version "v2",
#: lie in [0, 10] a step ("v1" is unbounded; rows do not record it) (e.g. button-press-topdown-
#: wall-v3's compute_reward: 5 * hamacher_product(...) + 5 * button_pressed).
#: A mean return under 1% of the most an episode can earn is "near 0": a
#: percentage of it swings by tens of percent on a few reward units, so the
#: difference is reported in return units and no margin applies.
MAX_REWARD = 10.0
NEAR_ZERO = 0.01
#: same_policy.py's defaults, for rows that do not store them.
DEFAULT_STEPS = 500
DEFAULT_MARGIN = 0.10


def verdict(low: float, high: float, margin: float | None = None) -> str:
    if margin is not None and -margin < low and high < margin:
        return "equivalent"
    if low > 0 or high < 0:
        return "different"
    return "no difference found"


def success_verdicts(row: dict) -> tuple[str, str]:
    """Verdicts on the stored 90% Newcombe interval of the success-rate
    difference, at the run's margin and at SUCCESS_MARGIN. The stored bounds
    are rounded to 1e-4, which can only matter for a bound that close to a
    margin."""
    low, high = row["success_diff_ci90"]
    return (
        verdict(low, high, row.get("margin", DEFAULT_MARGIN)),
        verdict(low, high, SUCCESS_MARGIN),
    )


def welch(a: dict, b: dict) -> tuple[float, float, float] | None:
    """b's mean return minus a's and its Welch 90% interval, from each side's
    mean, sd (ddof=1) and episodes; None when a side has under two episodes."""
    na, nb = a["episodes"], b["episodes"]
    if na < 2 or nb < 2:
        return None
    va, vb = a["return_std"] ** 2 / na, b["return_std"] ** 2 / nb
    difference = b["return_mean"] - a["return_mean"]
    if va + vb == 0:
        return difference, difference, difference
    # Welch-Satterthwaite degrees of freedom.
    df = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
    half = stats.t.ppf(0.95, df) * math.sqrt(va + vb)
    return difference, difference - half, difference + half


def return_comparison(row: dict) -> dict:
    """The mean-return difference (metaworld-mjx minus Meta-World) with its
    Welch 90% interval, in percent of Meta-World's mean (taken as exact) or,
    when that mean is near 0, in return units; its verdict at RETURN_MARGIN
    (none near 0); and the episodes a side whose interval is as narrow as the
    margin (normal approximation, equal episodes; with fewer, no outcome can
    show equivalence)."""
    a, b = row["metaworld"], row["mjx"]
    interval = welch(a, b)
    reachable = MAX_REWARD * row.get("steps", DEFAULT_STEPS)
    near_zero = abs(a["return_mean"]) < NEAR_ZERO * reachable
    out = {
        "unit": "return" if near_zero else "%",
        "interval": None,
        "verdict": None,
        "episodes_needed": None,
    }
    if interval is not None:
        scale = 1.0 if near_zero else 100 / abs(a["return_mean"])
        out["interval"] = tuple(scale * x for x in interval)
        margin = None if near_zero else 100 * RETURN_MARGIN
        out["verdict"] = verdict(*out["interval"][1:], margin)
    if interval is not None and not near_zero:
        # Both spreads over Meta-World's mean, the margin's base: the
        # difference in percent has variance (sd_a^2 + sd_b^2) / (n mean_a^2).
        cv_a = a["return_std"] / abs(a["return_mean"])
        cv_b = b["return_std"] / abs(a["return_mean"])
        needed = (Z_95 * math.hypot(cv_a, cv_b) / RETURN_MARGIN) ** 2
        # A Welch interval needs two episodes a side.
        out["episodes_needed"] = max(2.0, needed)
    return out


def one_step(rows: list[dict]) -> str:
    lines = [
        "| Task | States | Reset gap | Hand | Gripper | Objects | Reward gap max | median | Success disagrees |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda r: r["task"]):
        g = r["obs_gap_max"]
        lines.append(
            f"| {r['task']} | {r['states']} | {r['reset_obs_gap_max']:.0e}"
            f" | {g['hand']:.0e} | {g['gripper']:.0e} | {g['objects']:.0e}"
            f" | {r['reward_gap_max']:.2g} | {r['reward_gap_median']:.1g}"
            f" | {r['success_disagreements']}/{r['states']} |"
        )
    return "\n".join(lines)


def _verdict_cell(name: str | None, margin: str) -> str:
    if name is None:
        return "—"
    return f"equivalent within ±{margin}" if name == "equivalent" else name


def same_policy(rows: list[dict]) -> str:
    lines = [
        "| Task | Solver | Success, Meta-World | Success, metaworld-mjx | Difference, 90% CI | Verdict, run's margin | Verdict, ±5 points | Steps to success (median) |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    for r in rows:
        a, b = r["metaworld"], r["mjx"]
        low, high = r["success_diff_ci90"]
        at_run, at_five = success_verdicts(r)
        run_margin = f"{100 * r.get('margin', DEFAULT_MARGIN):.0f} points"
        lines.append(
            f"| {r['task']} | {r['config']} | {a['successes']}/{a['episodes']}"
            f" | {b['successes']}/{b['episodes']} | {low:+.2f} to {high:+.2f}"
            f" | {_verdict_cell(at_run, run_margin)}"
            f" | {_verdict_cell(at_five, '5 points')}"
            f" | {a['steps_to_success_median']} / {b['steps_to_success_median']} |"
        )
    lines += [
        "",
        "| Task | Solver | Return, Meta-World (mean, sd) | Return, metaworld-mjx (mean, sd) | Difference, Welch 90% CI | Verdict, ±5% | Episodes a side for ±5% |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    near_zero = False
    for r in rows:
        a, b = r["metaworld"], r["mjx"]
        c = return_comparison(r)
        if c["interval"] is None:
            difference = "—"
        elif c["unit"] == "%":
            d, low, high = c["interval"]
            difference = f"{d:+.1f}% ({low:+.1f}% to {high:+.1f}%)"
        else:
            near_zero = True
            d, low, high = c["interval"]
            difference = f"{d:+.1f} ({low:+.1f} to {high:+.1f}), absolute"
        needed = c["episodes_needed"]
        lines.append(
            f"| {r['task']} | {r['config']}"
            f" | {a['return_mean']:.0f}, {a['return_std']:.0f}"
            f" | {b['return_mean']:.0f}, {b['return_std']:.0f}"
            f" | {difference} | {_verdict_cell(c['verdict'], '5%')}"
            f" | {'—' if needed is None else math.ceil(needed)} |"
        )
    if near_zero:
        lines += [
            "",
            (
                "Absolute: Meta-World's mean return is under 1% of the most an"
                " episode can earn (10 a step), so a percentage of it would swing on"
                " a few reward units; the difference is in return units and no"
                " margin applies."
            ),
        ]
    return "\n".join(lines)


def drift(rows: list[dict]) -> str:
    steps = ("1", "10", "50", "100", "500")
    lines = [
        "| Task | Actions | Objects' gap, median (max), at step "
        + " | ".join(steps)
        + " | Object > 1 mm, first step: median (earliest) | > 1 cm | Successes |",
        "|---|---|" + "---:|" * (len(steps) + 3),
    ]

    def first(f: dict) -> str:
        median = "never" if f["median"] is None else f"{f['median']:.0f}"
        earliest = "never" if f["earliest"] is None else f"{f['earliest']}"
        return f"{median} ({earliest})"

    for r in sorted(rows, key=lambda r: (r["task"], r["actions"])):
        gaps = [r["gap"].get(s, {}).get("objects") for s in steps]
        cells = [f"{g['median']:.0e} ({g['max']:.0e})" if g else "" for g in gaps]
        f = r["first_object_step_above"]
        lines.append(
            f"| {r['task']} | {r['actions']} | "
            + " | ".join(cells)
            + f" | {first(f['1mm'])} | {first(f['1cm'])}"
            f" | {r['successes']['metaworld']} / {r['successes']['mjx']} of {r['episodes']} |"
        )
    return "\n".join(lines)


def main() -> None:
    for path in sys.argv[1:]:
        with open(path) as lines:
            rows = [json.loads(line) for line in lines]
        print(f"<!-- {path} -->")
        if "first_object_step_above" in rows[0]:
            print(drift(rows))
        else:
            print(same_policy(rows) if "verdict" in rows[0] else one_step(rows))
        print()


if __name__ == "__main__":
    main()

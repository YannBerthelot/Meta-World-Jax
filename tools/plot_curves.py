"""The learning-curve figure and tables, from tools/curves.py's records (JSON
lines, one row per side, task and seed: steps, returns, success).

Every summary over seeds is an interquartile mean (IQM: the mean of the
middle half, int(n / 4) seeds cut from each end, as scipy.stats.trim_mean(x,
0.25) and rliable compute it), with a 95% percentile bootstrap interval, each
side's seeds resampled on their own; never a mean. Each task's panels show the
IQM over seeds of the evaluation return and of the success rate at each
evaluation, with its pointwise 95% band. The tables compare final values, a
seed's mean over its last 10 evaluations (the last 100,000 steps at
curves.py's default --eval-every):

* the return's IQM on metaworld-mjx over Meta-World's, less 1, with its 95%
  interval, and its verdict against the margin of +-5% of Meta-World's IQM,
  fixed before the runs: "within" when the interval lies inside it, "outside"
  when it lies beyond it, else "undecided"; "power" is the chance of "within"
  when the two sides are the same (power: simulated, both sides' finals drawn
  from one normal law with the spread observed, pooled), at the seeds run;
* the success rate's IQM difference in points, with its 95% interval.

seeds_for_power gives the seeds a side needs for 80% power at a spread;
tools/curves_jobs.py sizes stage 2 with it.

    uv run --with matplotlib python tools/plot_curves.py curves/*.jsonl --out docs/
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

SIDES = {"metaworld": "Meta-World (C MuJoCo)", "metaworld-mjx": "metaworld-mjx (Warp)"}
REFERENCE, OURS = SIDES
METRICS = {"returns": "evaluation return", "success": "success rate"}
# The reference palette's first two categorical slots, stepped per surface,
# as gymnasium-mjx's figure.
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "muted": "#52514e",
        "grid": "#e1e0d9",
        REFERENCE: "#2a78d6",
        OURS: "#eb6834",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "muted": "#c3c2b7",
        "grid": "#2c2c2a",
        REFERENCE: "#3987e5",
        OURS: "#d95926",
    },
}
LAST_EVALUATIONS = 10
MARGIN = 0.05
LEVEL = 0.95  # the owner's rule: IQM with 95% bootstrap intervals
RESAMPLES = 10_000  # the tables' bootstrap
BAND_RESAMPLES = 2_000  # the curves', at every evaluation
POWER = 0.8
EXPERIMENTS = 1_000  # simulated experiments a power, +-0.013 at 0.8
SIMULATION_RESAMPLES = 2_000
PER_ROW = 5


def read_runs(paths: list[Path]) -> dict:
    runs: dict = defaultdict(lambda: defaultdict(list))
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                runs[row["task"]][row["side"]].append(row)
    # Only tasks with both sides, each with 2 seeds or more, make a comparison.
    return {
        task: sides
        for task, sides in runs.items()
        if all(len(sides[side]) >= 2 for side in SIDES)
    }


def figure(runs: dict, theme: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    tasks = sorted(runs)
    columns = min(PER_ROW, len(tasks))
    groups = math.ceil(len(tasks) / columns)
    plt.rcParams.update({"font.size": 9, "text.color": theme["ink"]})
    fig, axes = plt.subplots(
        2 * groups, columns, figsize=(3.0 * columns, 4.4 * groups), squeeze=False
    )
    fig.patch.set_facecolor(theme["surface"])
    for axis in axes.flat:
        axis.set_visible(False)
    for index, task in enumerate(tasks):
        for offset, (metric, label) in enumerate(METRICS.items()):
            axis = axes[2 * (index // columns) + offset][index % columns]
            axis.set_visible(True)
            axis.set_facecolor(theme["surface"])
            seeds = []
            for side, name in SIDES.items():
                rows = runs[task][side]
                steps = np.asarray(rows[0]["steps"]) / 1e6
                values = np.asarray([row[metric] for row in rows])
                middle, low, high = curve_band(values, np.random.default_rng(0))
                color = theme[side]
                axis.fill_between(steps, low, high, color=color, alpha=0.2, lw=0)
                axis.plot(steps, middle, color=color, lw=2, label=name)
                seeds.append(str(len(rows)))
            if offset == 0:
                title = f"{task}  ({' vs '.join(seeds)} seeds)"
                axis.set_title(title, fontsize=9, color=theme["ink"])
            else:
                axis.set_xlabel("environment steps (millions)", color=theme["muted"])
                axis.set_ylim(-0.05, 1.05)
            if index % columns == 0:
                axis.set_ylabel(label, color=theme["muted"])
            axis.grid(axis="y", color=theme["grid"], lw=0.6)
            axis.tick_params(colors=theme["muted"], length=0)
            for edge, spine in axis.spines.items():
                spine.set_visible(edge == "bottom")
                spine.set_color(theme["grid"])
    handles, labels = axes[0][0].get_legend_handles_labels()
    legend = fig.legend(
        handles, labels, loc="upper center", ncol=2, frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )  # fmt: skip
    for text in legend.get_texts():
        text.set_color(theme["ink"])
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.06 / groups))
    fig.savefig(out, dpi=150, facecolor=theme["surface"])
    plt.close(fig)


def finals(rows: list[dict], metric: str) -> list[float]:
    """Each seed's final value: its own mean over its last evaluations."""
    return [statistics.mean(row[metric][-LAST_EVALUATIONS:]) for row in rows]


def iqm(values, axis: int = -1) -> np.ndarray:
    """The interquartile mean along axis: int(n / 4) values cut from each
    end, the mean of the rest (scipy.stats.trim_mean(values, 0.25))."""
    ordered = np.sort(np.asarray(values, float), axis=axis)
    n = ordered.shape[axis]
    return np.take(ordered, np.arange(n // 4, n - n // 4), axis=axis).mean(axis=axis)


def resampled(values: np.ndarray, rng: np.random.Generator, times: int) -> np.ndarray:
    """values' seeds (its first axis) drawn with replacement, times over."""
    return values[rng.integers(0, len(values), (times, len(values)))]


def interval(resamples: np.ndarray) -> np.ndarray:
    """The 95% percentile interval of a bootstrap's resamples (first axis)."""
    return np.quantile(resamples, [(1 - LEVEL) / 2, (1 + LEVEL) / 2], axis=0)


def curve_band(values, rng: np.random.Generator) -> tuple:
    """The IQM over seeds (axis 0) at every evaluation, and its pointwise 95%
    bootstrap band."""
    values = np.asarray(values, float)
    low, high = interval(iqm(resampled(values, rng, BAND_RESAMPLES), axis=1))
    return iqm(values, axis=0), low, high


def relative_difference(reference, ours, rng, times: int = RESAMPLES) -> tuple:
    """IQM(ours) / IQM(reference) - 1 and its 95% bootstrap interval: each
    side's seeds resampled on their own, the ratio taken in every resample,
    so that the interval holds the base's uncertainty too."""
    a, b = (np.asarray(x, float) for x in (reference, ours))
    ratios = iqm(resampled(b, rng, times)) / iqm(resampled(a, rng, times)) - 1
    low, high = interval(ratios)
    return float(iqm(b) / iqm(a) - 1), float(low), float(high)


def point_difference(reference, ours, rng, times: int = RESAMPLES) -> tuple:
    """IQM(ours) - IQM(reference) and its 95% bootstrap interval."""
    a, b = (np.asarray(x, float) for x in (reference, ours))
    low, high = interval(iqm(resampled(b, rng, times)) - iqm(resampled(a, rng, times)))
    return float(iqm(b) - iqm(a)), float(low), float(high)


def verdict(low: float, high: float) -> str:
    if -MARGIN < low and high < MARGIN:
        return "within"
    return "outside" if high < -MARGIN or low > MARGIN else "undecided"


def spread(reference, ours) -> float:
    """Both sides' standard deviation over seeds, pooled, over Meta-World's
    IQM (the margin's base): the simulation's coefficient of variation."""
    variances = [np.var(np.asarray(x, float), ddof=1) for x in (reference, ours)]
    return float(np.sqrt(np.mean(variances)) / iqm(reference))


def power(seeds: int, cv: float, rng, experiments: int | None = None) -> float:
    """The chance of "within" when both sides are the same: each simulated
    experiment (EXPERIMENTS by default) draws seeds finals a side from one
    normal law of mean 1 and standard deviation cv, and judges them as
    return_table judges a task."""
    within, experiments = 0, experiments or EXPERIMENTS
    for _ in range(experiments):
        a, b = 1 + cv * rng.standard_normal((2, seeds))
        _, low, high = relative_difference(a, b, rng, SIMULATION_RESAMPLES)
        within += verdict(low, high) == "within"
    return within / experiments


def seeds_for_power(cv: float, most: int, rng) -> tuple[int, float]:
    """The fewest seeds a side, 2 to most, with POWER at cv, and their power
    (most and its power if none reaches it). Bisection: the power grows with
    the seeds."""
    best = power(most, cv, rng)
    if best < POWER:
        return most, best
    low, high = 2, most
    while low < high:
        middle = (low + high) // 2
        if (found := power(middle, cv, rng)) >= POWER:
            high, best = middle, found
        else:
            low = middle + 1
    return high, best


def return_table(runs: dict, rng: np.random.Generator, most: int = 100) -> str:
    header = (
        "| Task | Seeds | Meta-World | metaworld-mjx | Difference (95% CI)"
        " | Within ±5% | Power | Seeds for 80% |"
    )
    lines = [header, "|---|---|---|---|---|---|---|---|"]
    for task in sorted(runs):
        reference, ours = (finals(runs[task][side], "returns") for side in SIDES)
        shift, low, high = relative_difference(reference, ours, rng)
        cv, seeds = spread(reference, ours), min(len(reference), len(ours))
        needed, reached = seeds_for_power(cv, most, rng)
        lines.append(
            f"| {task} | {len(reference)} / {len(ours)} | {iqm(reference):,.0f}"
            f" | {iqm(ours):,.0f} | {100 * shift:+.1f}%"
            f" ({100 * low:+.1f}% to {100 * high:+.1f}%) | {verdict(low, high)}"
            f" | {power(seeds, cv, rng):.2f} (cv {cv:.3f})"
            f" | {needed if reached >= POWER else f'> {most}'} |"
        )
    return "\n".join(lines)


def success_table(runs: dict, rng: np.random.Generator) -> str:
    lines = [
        "| Task | Meta-World | metaworld-mjx | Difference, points (95% CI) |",
        "|---|---|---|---|",
    ]
    for task in sorted(runs):
        reference, ours = (finals(runs[task][side], "success") for side in SIDES)
        shift, low, high = (100 * x for x in point_difference(reference, ours, rng))
        lines.append(
            f"| {task} | {iqm(reference):.2f} | {iqm(ours):.2f} | {shift:+.1f}"
            f" ({low:+.1f} to {high:+.1f}) |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("curves", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    runs = read_runs(arguments.curves)
    arguments.out.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        figure(runs, theme, arguments.out / f"curves-{name}.png")
    rng = np.random.default_rng(0)
    print(return_table(runs, rng), success_table(runs, rng), sep="\n\n")


if __name__ == "__main__":
    main()

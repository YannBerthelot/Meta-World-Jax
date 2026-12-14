"""The learning-curve figure and tables, from tools/curves.py's records (JSON
lines, one row per side, task and seed: steps, returns, success).

Each task's panels show the mean over seeds of the evaluation return and of
the success rate, with a 95% band (normal approximation). The tables compare
final values, the mean of each seed's last 10 evaluations (the last 100,000
steps at curves.py's default --eval-every):

* the return's difference in percent of Meta-World's mean, with a 90%
  interval (two one-sided tests at 5%), and its verdict against the margin of
  +-5% of Meta-World's final return, fixed before the runs: "within" when the
  interval lies inside it, "outside" when it lies beyond it, else "undecided";
  "seeds for 5%" is the number of seeds a side would need for the interval to
  fit the margin, at the spreads observed, n = (1.68 * sqrt(cv_a^2 + cv_b^2)
  / 0.05)^2, both coefficients of variation over Meta-World's mean (the
  margin's base), at least 2 (seeds_needed; tools/curves_jobs.py sizes runs
  with it);
* the success rate's difference in points, with a 90% interval.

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
Z_90 = 1.645  # two one-sided tests at 5%
Z_SEEDS = 1.68  # the seed-count rule's, as gymnasium-mjx sized its seeds
PER_ROW = 5


def read_runs(paths: list[Path]) -> dict:
    runs: dict = defaultdict(lambda: defaultdict(list))
    for path in paths:
        for line in path.read_text().splitlines():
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
                mean = values.mean(axis=0)
                band = 1.96 * values.std(axis=0, ddof=1) / np.sqrt(len(rows))
                color = theme[side]
                axis.fill_between(
                    steps, mean - band, mean + band, color=color, alpha=0.2, lw=0
                )
                axis.plot(steps, mean, color=color, lw=2, label=name)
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
    return [statistics.mean(row[metric][-LAST_EVALUATIONS:]) for row in rows]


def difference(reference: list[float], ours: list[float]) -> tuple[float, float]:
    """The difference of the means and its standard error (Welch)."""
    error = math.sqrt(
        statistics.variance(reference) / len(reference)
        + statistics.variance(ours) / len(ours)
    )
    return statistics.mean(ours) - statistics.mean(reference), error


def seeds_needed(reference: list[float], ours: list[float]) -> int:
    """Seeds a side needs for the 90% interval of the final return's
    difference to be as narrow as the margin, at these spreads."""
    base = statistics.mean(reference)
    spread = [statistics.stdev(x) / base for x in (reference, ours)]
    return max(2, math.ceil((Z_SEEDS * math.hypot(*spread) / MARGIN) ** 2))


def return_table(runs: dict) -> str:
    header = (
        "| Task | Seeds | Meta-World | metaworld-mjx | Difference (90% CI)"
        " | Within ±5% | Seeds for 5% |"
    )
    lines = [header, "|---|---|---|---|---|---|---|"]
    for task in sorted(runs):
        reference, ours = (finals(runs[task][side], "returns") for side in SIDES)
        base = statistics.mean(reference)
        shift, error = difference(reference, ours)
        low, high = ((shift + sign * Z_90 * error) / base for sign in (-1, 1))
        verdict = (
            "within"
            if -MARGIN < low and high < MARGIN
            else "outside"
            if high < -MARGIN or low > MARGIN
            else "undecided"
        )
        needed = seeds_needed(reference, ours)
        lines.append(
            f"| {task} | {len(reference)} / {len(ours)} | {base:,.0f}"
            f" | {statistics.mean(ours):,.0f} | {100 * shift / base:+.1f}%"
            f" ({100 * low:+.1f}% to {100 * high:+.1f}%) | {verdict} | {needed} |"
        )
    return "\n".join(lines)


def success_table(runs: dict) -> str:
    lines = [
        "| Task | Meta-World | metaworld-mjx | Difference, points (90% CI) |",
        "|---|---|---|---|",
    ]
    for task in sorted(runs):
        reference, ours = (finals(runs[task][side], "success") for side in SIDES)
        shift, error = difference(reference, ours)
        low, high = (100 * (shift + sign * Z_90 * error) for sign in (-1, 1))
        lines.append(
            f"| {task} | {statistics.mean(reference):.2f}"
            f" | {statistics.mean(ours):.2f} | {100 * shift:+.1f}"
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
    print(return_table(runs), success_table(runs), sep="\n\n")


if __name__ == "__main__":
    main()

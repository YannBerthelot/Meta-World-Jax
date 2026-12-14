"""Markdown tables from the checks' raw results in docs/data/.

    python tools/report.py docs/data/one-step-all.jsonl
    python tools/report.py docs/data/same-policy.jsonl docs/data/same-policy-after-fixes.jsonl
    python tools/report.py docs/data/drift-gpu.jsonl
"""

from __future__ import annotations

import json
import sys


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


def same_policy(rows: list[dict]) -> str:
    lines = [
        "| Task | Solver | Success, Meta-World | Success, metaworld-mjx | Difference, 90% CI | Verdict | Steps to success (median) | Return (mean) |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    for r in rows:
        a, b = r["metaworld"], r["mjx"]
        low, high = r["success_diff_ci90"]
        lines.append(
            f"| {r['task']} | {r['config']} | {a['successes']}/{a['episodes']}"
            f" | {b['successes']}/{b['episodes']} | {low:+.2f} to {high:+.2f}"
            f" | {r['verdict'].lower()} | {a['steps_to_success_median']} / {b['steps_to_success_median']}"
            f" | {a['return_mean']:.0f} / {b['return_mean']:.0f}"
            f" ({100 * (b['return_mean'] / a['return_mean'] - 1):+.0f}%) |"
        )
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
            f"| {r['task']} | {r['actions']} | " + " | ".join(cells)
            + f" | {first(f['1mm'])} | {first(f['1cm'])}"
            f" | {r['successes']['metaworld']} / {r['successes']['mjx']} of {r['episodes']} |"
        )
    return "\n".join(lines)


def main() -> None:
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in open(path)]
        print(f"<!-- {path} -->")
        if "first_object_step_above" in rows[0]:
            print(drift(rows))
        else:
            print(same_policy(rows) if "verdict" in rows[0] else one_step(rows))
        print()


if __name__ == "__main__":
    main()

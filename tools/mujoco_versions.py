"""Meta-World against itself on two MuJoCo releases: the oracle's own spread.

Meta-World 3.1.2 pins mujoco==3.3.0 on Python < 3.14 and allows any 3.x from
3.3.0 on Python 3.14 and later; this project checks against it on MuJoCo
3.10. How much do Meta-World's own expert results move between those MuJoCo
releases? `run` plays Meta-World's scripted expert (same_policy.py's
Meta-World side: frozen reset vectors from a seeded numpy generator, so both
releases see the same goals, episode for episode) and writes one row per
task with the MuJoCo and Meta-World versions it ran on. `compare` pairs two
such files by task and prints each task's success difference (Newcombe 90%
interval) and return difference.

Only Meta-World, MuJoCo, NumPy and JAX (for the import of same_policy) are
needed, so it runs in a venv with Meta-World's own MuJoCo pin:

    python tools/mujoco_versions.py run --task pick-place-v3 --out a.jsonl
    python tools/mujoco_versions.py compare a.jsonl b.jsonl
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import time
from importlib.metadata import version

from checkout import committed
from same_policy import metaworld_side, newcombe


def run(arguments: argparse.Namespace) -> None:
    import metaworld.env_dict as env_dict
    import mujoco

    tasks = arguments.task or list(env_dict.ALL_V3_ENVIRONMENTS)
    commit = committed()  # before the run: a refusal costs nothing
    for task in tasks:
        start = time.time()
        summary = metaworld_side(
            task, arguments.episodes, arguments.steps, arguments.seed
        )
        row = {
            "task": task,
            "episodes": arguments.episodes,
            "steps": arguments.steps,
            "seed": arguments.seed,
            "metaworld": summary,
            "mujoco": mujoco.__version__,
            "metaworld_version": version("metaworld"),
            "python": platform.python_version(),
            "host": socket.gethostname(),
            "commit": commit,
            "seconds": round(time.time() - start, 1),
        }
        print(
            f"{task:28s} MuJoCo {row['mujoco']}: success"
            f" {summary['successes']}/{summary['episodes']},"
            f" return {summary['return_mean']:.0f}",
            flush=True,
        )
        if arguments.out:
            with open(arguments.out, "a") as handle:
                handle.write(json.dumps(row) + "\n")


def compare(arguments: argparse.Namespace) -> None:
    def load(path: str) -> dict:
        return {row["task"]: row for row in map(json.loads, open(path))}

    first, second = load(arguments.first), load(arguments.second)
    for task in sorted(set(first) & set(second)):
        a, b = first[task]["metaworld"], second[task]["metaworld"]
        low, high = newcombe(
            a["successes"], a["episodes"], b["successes"], b["episodes"]
        )
        change = (
            100 * (b["return_mean"] / a["return_mean"] - 1)
            if a["return_mean"]
            else float("nan")
        )
        print(
            f"{task:28s} MuJoCo {first[task]['mujoco']} -> {second[task]['mujoco']}:"
            f" success {a['successes']} -> {b['successes']} of {a['episodes']}"
            f" (90% CI {low:+.3f} to {high:+.3f}),"
            f" steps {a['steps_to_success_median']} -> {b['steps_to_success_median']},"
            f" return {a['return_mean']:.0f} -> {b['return_mean']:.0f} ({change:+.1f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--task", nargs="*")
    runner.add_argument("--episodes", type=int, default=256)
    runner.add_argument("--steps", type=int, default=500)
    runner.add_argument("--seed", type=int, default=0)
    runner.add_argument("--out")
    comparer = sub.add_parser("compare")
    comparer.add_argument("first")
    comparer.add_argument("second")
    arguments = parser.parse_args()
    if arguments.action == "run":
        run(arguments)
    else:
        compare(arguments)


if __name__ == "__main__":
    main()

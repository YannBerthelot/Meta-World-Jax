"""labd job files for the learning-curve comparison (tools/curves.py).

One job per side, task and seed, run from a pinned clone (--repo, made by
tools/curves_venv.sh: the commit the jobs record, nothing changed or added,
the learning venv in it). Each job checks first that the clone is still at
that commit and unchanged, and refuses to run otherwise. The Meta-World side
runs on the CPU (gpu = "none", JAX_PLATFORMS=cpu, single-threaded XLA); the
metaworld-mjx side on any GPU. Both resume (checkpoint = true: run again,
tools/curves.py goes on from its last chunk).

Each job's RAM, VRAM and hours come from a
pilot's chunk records (OUT.chunks.jsonl), never guessed: the largest peak
memory times --margin, and the hours of --steps at the slowest steady pilot
rate times --hours-margin. The expected job-hours (pilot rate, no margin) go
in each file's header. labd never reuses a job id, even a cancelled one: a
new submission takes a new --tag.

    python tools/curves_jobs.py --pilot pilot/*.chunks.jsonl --repo CLONE \\
        --runs RUNS --out jobs/ --tag a --seeds 10
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from curves import SIDES

MT10 = (
    "reach-v3",
    "push-v3",
    "pick-place-v3",
    "door-open-v3",
    "drawer-open-v3",
    "drawer-close-v3",
    "button-press-topdown-v3",
    "peg-insert-side-v3",
    "window-open-v3",
    "window-close-v3",
)
ENV = {
    "metaworld": {
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false"
        " intra_op_parallelism_threads=1",
    },
    "metaworld-mjx": {
        "JAX_PLATFORMS": "cuda,cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "LD_LIBRARY_PATH": "",
    },
}
CPUS = {"metaworld": 2, "metaworld-mjx": 1}


def pilot_sizes(paths: list[Path]) -> dict:
    """Per side: the peak host and device memory of any pilot chunk (GB), and
    the slowest steady rate (seconds per step, chunks after the first, which
    compiles and waits for learning_starts)."""
    sizes: dict = {}
    for path in paths:
        chunks = [json.loads(line) for line in path.read_text().splitlines()]
        empty = {"rss_gb": 0.0, "device_gb": 0.0, "rate": 0.0}
        size = sizes.setdefault(chunks[0]["side"], empty)
        size["rss_gb"] = max(size["rss_gb"], *(c["rss_gb"] for c in chunks))
        size["device_gb"] = max(
            size["device_gb"], *(c["device_peak_gb"] for c in chunks)
        )
        for chunk in chunks[1:] or chunks:
            rate = chunk["wall_s"] / (chunk["end"] - chunk["start"])
            size["rate"] = max(size["rate"], rate)
    return sizes


def pinned(repo: str) -> str:
    """The clone's commit; a clone with changes or added files is refused."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", repo, *arguments]
        return subprocess.run(
            command, check=True, capture_output=True, text=True
        ).stdout

    if status := git("status", "--porcelain"):
        sys.exit(f"{repo} has changes or added files, not a pinned clone:\n{status}")
    return git("rev-parse", "HEAD").strip()


def toml(value) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {toml(v)}" for k, v in value.items()) + " }"
    return json.dumps(value)


def job(side: str, task: str, seed: int, size: dict, head: str, args) -> str:
    stem = f"{args.runs}/{side}-{task}-{seed}"
    run = (
        f".venv/bin/python tools/curves.py --side {side} --task {task}"
        f" --seed {seed} --steps {args.steps} --out {stem}.jsonl"
    )
    log = f"{stem}.log"
    guard = (
        f'[ "$(git rev-parse HEAD)" = {head} ] && [ -z "$(git status --porcelain)" ]'
        f' || {{ echo "the clone is not {head}, unchanged" >> {log}; exit 2; }}'
    )
    command = f'{guard}; {run} >> {log} 2>&1; s=$?; echo "exit $s" >> {log}; exit $s'
    fields = {
        "id": f"mwmjx-curves-{args.tag}-{side}-{task}-s{seed:02d}",
        "project": "metaworld-mjx",
        "kind": "learning",
        **({"level": args.level} if args.level else {}),
        "cmd": ["bash", "-c", command],
        "cwd": args.repo,
        "env": ENV[side],
        "gpu": "none" if side == "metaworld" else "any",
        "ram_gb": math.ceil(2 * size["rss_gb"] * args.margin) / 2,
        "cpus": CPUS[side],
        "max_hours": math.ceil(size["rate"] * args.steps / 3600 * args.hours_margin),
        "retries": 1,
        "checkpoint": True,
    }
    if side == "metaworld-mjx":
        # XLA's peak, plus the CUDA context and Warp's own buffers.
        fields["vram_gb"] = math.ceil(2 * (size["device_gb"] + 1) * args.margin) / 2
    return "[[jobs]]\n" + "".join(f"{k} = {toml(v)}\n" for k, v in fields.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot", type=Path, nargs="+", required=True)
    parser.add_argument("--repo", required=True, help="pinned clone, with .venv")
    parser.add_argument("--runs", required=True, help="where records and logs go")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=MT10)
    parser.add_argument("--seeds", type=int, default=10, help="per side and task")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--tag", required=True, help="new for every submission")
    parser.add_argument("--level", help="P1, P2 or P3 (default: the project's)")
    parser.add_argument("--margin", type=float, default=1.5, help="on memory")
    parser.add_argument("--hours-margin", type=float, default=2.0)
    args = parser.parse_args()
    args.repo = str(Path(args.repo).resolve())
    if Path(args.runs).resolve().is_relative_to(args.repo):
        sys.exit("--runs inside the clone would leave it changed")
    head, sizes = pinned(args.repo), pilot_sizes(args.pilot)
    plan = {task: list(range(args.seeds)) for task in args.tasks}
    args.out.mkdir(parents=True, exist_ok=True)
    Path(args.runs).mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        jobs = [
            job(side, task, seed, sizes[side], head, args)
            for task, seeds in plan.items()
            for seed in seeds
        ]
        hours = len(jobs) * sizes[side]["rate"] * args.steps / 3600
        header = (
            f"# tools/curves_jobs.py: {side}, {len(jobs)} jobs ({plan}),"
            f" {args.steps:,} steps, metaworld-mjx {head} in {args.repo}.\n"
            f"# Sizes: the pilot's {json.dumps(sizes[side])} (rate: s per step),"
            f" memory x {args.margin}, hours x {args.hours_margin}.\n"
            f"# Expected: {hours:,.0f} job-hours at the pilot's slowest rate.\n\n"
        )
        (args.out / f"{side}.jobs.toml").write_text(header + "\n".join(jobs))
        print(f"{args.out / f'{side}.jobs.toml'}: {len(jobs)} jobs, {hours:,.0f} h")


if __name__ == "__main__":
    main()

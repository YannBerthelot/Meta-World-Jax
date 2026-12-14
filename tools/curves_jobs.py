"""labd job files for the learning-curve comparison (tools/curves.py).

One job per side, task and seed, each resumable (checkpoint = true: run again,
tools/curves.py goes on from its last chunk). The Meta-World side runs on the
CPU (gpu = "none", JAX_PLATFORMS=cpu, single-threaded XLA, as gymnasium-mjx's
Gymnasium jobs); the metaworld-mjx side on any GPU. Each job's RAM, VRAM and
hours come from a pilot's chunk records (OUT.chunks.jsonl of
tools/curves.py), never guessed: the largest peak memory times --margin, and
the hours of --steps at the slowest pilot's rate times --hours-margin. labd
never reuses a job id, even a cancelled one: a new submission takes a new
--tag.

    python tools/curves_jobs.py --pilot pilot/*.chunks.jsonl --repo REPO \\
        --runs RUNS --out jobs/ --tag a   # then: lab submit jobs/metaworld.jobs.toml
"""

import argparse
import json
import math
import subprocess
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


def toml(value) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {toml(v)}" for k, v in value.items()) + " }"
    return json.dumps(value)


def job(side: str, task: str, seed: int, size: dict, args) -> str:
    stem = f"{args.runs}/{side}-{task}-{seed}"
    run = (
        f".venv/bin/python tools/curves.py --side {side} --task {task}"
        f" --seed {seed} --steps {args.steps} --out {stem}.jsonl"
    )
    log = f"{stem}.log"
    command = f'{run} >> {log} 2>&1; s=$?; echo "exit $s" >> {log}; exit $s'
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
    parser.add_argument("--repo", required=True, help="metaworld-mjx with .venv")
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
    git = ["git", "-C", args.repo, "rev-parse", "HEAD"]
    head = subprocess.run(git, check=True, capture_output=True, text=True)
    sizes = pilot_sizes(args.pilot)
    args.out.mkdir(parents=True, exist_ok=True)
    Path(args.runs).mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        jobs = [
            job(side, task, seed, sizes[side], args)
            for task in args.tasks
            for seed in range(args.seeds)
        ]
        header = (
            f"# tools/curves_jobs.py: {side}, {len(args.tasks)} tasks x"
            f" {args.seeds} seeds, {args.steps:,} steps, metaworld-mjx"
            f" {head.stdout.strip()}.\n# Sizes: the pilot's {json.dumps(sizes[side])}"
            f" (rate: s per step), memory x {args.margin}, hours x"
            f" {args.hours_margin}.\n\n"
        )
        (args.out / f"{side}.jobs.toml").write_text(header + "\n".join(jobs))
        print(f"{args.out / f'{side}.jobs.toml'}: {len(jobs)} jobs")


if __name__ == "__main__":
    main()

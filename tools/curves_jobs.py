"""labd job files for the learning-curve comparison (tools/curves.py).

One job per side, task and seed (the Meta-World side), or per task and
--seeds-per-job seeds (metaworld-mjx, which trains them in one program: Ajax's
train(seed=[...]) and PlaygroundTask.for_seed; a job is named by its seed
range), run from a pinned clone (--repo, made by
tools/curves_venv.sh: the commit the jobs record, nothing changed or added,
the learning venv in it) at --commit, which must be on --branch
(origin/gpu-checks). Each job runs in --runs (C MuJoCo writes
MUJOCO_LOG.TXT to the working directory), checks first with git -C that the
clone is still at that commit and unchanged, and refuses to run otherwise. The Meta-World side
runs on the CPU (gpu = "none", JAX_PLATFORMS=cpu, single-threaded XLA); the
metaworld-mjx side on any GPU. Both resume (checkpoint = true: run again,
tools/curves.py goes on from its last chunk). The resume is checked on the
CPU only (tools/split_check.sh); on the GPU it is unchecked: a resumed
metaworld-mjx run may differ from one never interrupted.

Seeds come in two stages. Stage 1 (--seeds K): seeds 0 to K-1 of each task,
which measure the spread of the final return at the horizon. Stage 2
(--size-from, stage 1's rows): per task, the fewest seeds with 80% power
(plot_curves.seeds_for_power: the chance that the IQM's 95% bootstrap
interval lies within +-5% when the two sides are the same, simulated at the
spread measured), at most --max-seeds, less those already run; it prints the
power each task's seeds reach. Each job's RAM, VRAM and hours come from a
pilot's chunk records (OUT.chunks.jsonl), never guessed: the largest peak
memory times --margin, and the hours of --steps at the slowest steady pilot
rate times --hours-margin. A packed pilot's memory and time are taken per
seed and scaled to the job's seeds (memory beyond the first seed is likely
less than proportional, so it errs high; a job of the pilot's own size is
exact). The expected job-hours (pilot rate, no margin) go
in each file's header. labd never reuses a job id, even a cancelled one: a
new submission takes a new --tag.

    python tools/curves_jobs.py --pilot pilot/*.chunks.jsonl --repo CLONE \\
        --runs RUNS --out jobs/ --tag a --seeds 5          # stage 1
    python tools/curves_jobs.py ... --tag b --size-from RUNS/*.jsonl  # stage 2
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from curves import SIDES
from plot_curves import POWER, finals, power, read_runs, seeds_for_power, spread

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
        # PJRT_NPROC sizes XLA's CPU thread pools (xla/pjrt/utils.cc).
        "PJRT_NPROC": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
    },
    "metaworld-mjx": {
        "JAX_PLATFORMS": "cuda,cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "LD_LIBRARY_PATH": "",
    },
}
CPUS = {"metaworld": 2, "metaworld-mjx": 1}


def n_seeds(chunk: dict) -> int:
    """The seeds a pilot chunk trained together (one, for records without)."""
    return len(chunk.get("seeds", [0]))


def pilot_sizes(paths: list[Path]) -> dict:
    """Per side: the peak host and device memory of any pilot chunk (GB per
    seed of its job), and the slowest steady rate (seconds per step per seed,
    chunks after the first, which compiles and waits for learning_starts)."""
    sizes: dict = {}
    for path in paths:
        chunks = [json.loads(line) for line in path.read_text().splitlines()]
        empty = {"rss_gb": 0.0, "device_gb": 0.0, "rate": 0.0}
        size = sizes.setdefault(chunks[0]["side"], empty)
        size["rss_gb"] = max(
            size["rss_gb"], *(c["rss_gb"] / n_seeds(c) for c in chunks)
        )
        size["device_gb"] = max(
            size["device_gb"], *(c["device_peak_gb"] / n_seeds(c) for c in chunks)
        )
        for chunk in chunks[1:] or chunks:
            rate = chunk["wall_s"] / (chunk["end"] - chunk["start"]) / n_seeds(chunk)
            size["rate"] = max(size["rate"], rate)
    return sizes


def pinned(repo: str, commit: str, branch: str) -> str:
    """COMMIT in full, when the clone is at it, unchanged and without added
    files, and it is on BRANCH (fetched here): jobs run only code that was
    reviewed and merged there."""

    def git(*arguments: str, check: bool = True) -> subprocess.CompletedProcess:
        command = ["git", "-C", repo, *arguments]
        return subprocess.run(command, check=check, capture_output=True, text=True)

    if status := git("status", "--porcelain").stdout:
        sys.exit(f"{repo} has changes or added files, not a pinned clone:\n{status}")
    head = git("rev-parse", "HEAD").stdout.strip()
    if not head.startswith(commit):
        sys.exit(f"{repo} is at {head}, not {commit}")
    remote, _, name = branch.partition("/")
    git("fetch", "-q", remote, name)
    if git("merge-base", "--is-ancestor", head, branch, check=False).returncode:
        sys.exit(f"{head} is not on {branch}: merge it there first")
    return head


def stage_two(paths: list[Path], tasks, most: int, rng) -> dict[str, list[int]]:
    """Per task, the seeds stage 2 adds after the paired seeds of stage 1's
    rows, and a line on the power they reach."""
    runs, plan = read_runs(paths), {}
    for task in tasks:
        if task not in runs:
            print(f"{task}: fewer than 2 finished seeds a side, not sized")
            continue
        ran = [sorted(row["seed"] for row in runs[task][side]) for side in SIDES]
        if ran[0] != ran[1]:
            sys.exit(f"{task}: the sides ran seeds {ran[0]} and {ran[1]}")
        reference, ours = (finals(runs[task][side], "returns") for side in SIDES)
        cv = spread(reference, ours)
        needed, _ = seeds_for_power(cv, most, rng)
        n = max(len(ran[0]), needed)
        plan[task] = list(range(ran[0][-1] + 1, ran[0][-1] + 1 + n - len(ran[0])))
        print(
            f"{task}: cv {cv:.3f} (pooled, over Meta-World's IQM), {n} seeds:"
            f" power {power(n, cv, rng):.2f} (80% at {needed}"
            f"{'' if power(most, cv, rng) >= POWER else ' or more'})"
        )
    return plan


def toml(value) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {toml(v)}" for k, v in value.items()) + " }"
    return json.dumps(value)


def job(side: str, task: str, seeds: list[int], size: dict, head: str, args) -> str:
    """One job training ``seeds`` together: a file of records for each seed,
    one log and one set of chunks and checkpoint for the job."""
    first, last, repo = seeds[0], seeds[-1], args.repo
    stem = f"{args.runs}/{side}-{task}-{first}"
    stem += f"-{last}" if len(seeds) > 1 else ""
    run = (
        f"{repo}/.venv/bin/python {repo}/tools/curves.py --side {side}"
        f" --task {task} --seed {' '.join(map(str, seeds))} --steps {args.steps}"
        f" --out '{args.runs}/{side}-{task}-{{seed}}.jsonl'"
    )
    log = f"{stem}.log"
    name = f"s{first:02d}" + (f"-{last:02d}" if len(seeds) > 1 else "")
    refuse = f'{{ echo "the clone is not {head}, unchanged" >> {log}; exit 2; }}'
    guard = (
        f'[ "$(git -C {repo} rev-parse HEAD)" = {head} ]'
        f' && [ -z "$(git -C {repo} status --porcelain)" ] || {refuse}'
    )
    command = f'{guard}; {run} >> {log} 2>&1; s=$?; echo "exit $s" >> {log}; exit $s'
    fields = {
        "id": f"mwmjx-curves-{args.tag}-{side}-{task}-{name}",
        "project": "metaworld-mjx",
        "kind": "learning",
        **({"level": args.level} if args.level else {}),
        **({"session": args.session} if args.session else {}),
        "cmd": ["bash", "-c", command],
        "cwd": args.runs,
        "env": ENV[side],
        "gpu": "none" if side == "metaworld" else "any",
        "ram_gb": math.ceil(2 * size["rss_gb"] * len(seeds) * args.margin) / 2,
        "cpus": CPUS[side],
        "max_hours": math.ceil(
            size["rate"] * len(seeds) * args.steps / 3600 * args.hours_margin
        ),
        "retries": 1,
        "checkpoint": True,
    }
    if side == "metaworld-mjx":
        # XLA's peak, plus the CUDA context and Warp's own buffers.
        device = size["device_gb"] * len(seeds)
        fields["vram_gb"] = math.ceil(2 * (device + 1) * args.margin) / 2
    return "[[jobs]]\n" + "".join(f"{k} = {toml(v)}\n" for k, v in fields.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot", type=Path, nargs="+", required=True)
    parser.add_argument("--repo", required=True, help="pinned clone, with .venv")
    parser.add_argument("--commit", required=True, help="the clone's commit")
    parser.add_argument(
        "--branch", default="origin/gpu-checks", help="the commit must be on it"
    )
    parser.add_argument("--runs", required=True, help="where records and logs go")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=MT10)
    parser.add_argument("--seeds", type=int, default=5, help="stage 1, per task")
    parser.add_argument(
        "--seeds-per-job", type=int, default=1,
        help="metaworld-mjx seeds trained together in one GPU process",
    )  # fmt: skip
    parser.add_argument("--size-from", type=Path, nargs="+", help="stage 1 rows")
    parser.add_argument("--max-seeds", type=int, default=30, help="stage 2 cap")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--tag", required=True, help="new for every submission")
    parser.add_argument("--level", help="P1, P2 or P3 (default: the project's)")
    parser.add_argument("--session", help="the session labd tells of failures")
    parser.add_argument("--margin", type=float, default=1.5, help="on memory")
    parser.add_argument("--hours-margin", type=float, default=2.0)
    args = parser.parse_args()
    args.repo, args.runs = (str(Path(p).resolve()) for p in (args.repo, args.runs))
    if Path(args.runs).is_relative_to(args.repo):
        sys.exit("--runs inside the clone would leave it changed")
    head, sizes = pinned(args.repo, args.commit, args.branch), pilot_sizes(args.pilot)
    if args.size_from:
        rng = np.random.default_rng(0)
        plan = stage_two(args.size_from, args.tasks, args.max_seeds, rng)
    else:
        plan = {task: list(range(args.seeds)) for task in args.tasks}
    args.out.mkdir(parents=True, exist_ok=True)
    Path(args.runs).mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        k = args.seeds_per_job if side == "metaworld-mjx" else 1
        jobs = [
            job(side, task, group, sizes[side], head, args)
            for task, seeds in plan.items()
            for group in (seeds[i : i + k] for i in range(0, len(seeds), k))
        ]
        hours = sum(len(s) for s in plan.values()) * sizes[side]["rate"]
        hours *= args.steps / 3600
        header = (
            f"# tools/curves_jobs.py: {side}, {len(jobs)} jobs of {k} seeds ({plan}),"
            f" {args.steps:,} steps, metaworld-mjx {head} in {args.repo}.\n"
            f"# Sizes: the pilot's {json.dumps(sizes[side])} (rate: s per step),"
            f" memory x {args.margin}, hours x {args.hours_margin}.\n"
            f"# Expected: {hours:,.0f} job-hours at the pilot's slowest rate.\n\n"
        )
        (args.out / f"{side}.jobs.toml").write_text(header + "\n".join(jobs))
        print(f"{args.out / f'{side}.jobs.toml'}: {len(jobs)} jobs, {hours:,.0f} h")


if __name__ == "__main__":
    main()

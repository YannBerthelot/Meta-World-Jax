"""Environment steps per second: Meta-World (C MuJoCo) against metaworld-mjx.

Both sides take uniform random actions in [-1, 1] on Meta-World's MT1 task
(the goal observed, each episode on one of MT1(task, seed)'s 50 goals, drawn
at its reset) and start a new episode when one ends, as training does. No
task terminates and every episode is truncated at 500 steps, so all
environments of a batch end together; --steps is a whole number of
episodes, so each side pays its reset (50 steps of hand settling) once per
500 steps, as in training.

metaworld-mjx runs, on the default JAX device, a jitted scan of a vmapped
step over each episode, followed by a vmapped reset onto a goal drawn from
the same 50 (tools/curves.py's metaworld_goals). MuJoCo Warp gives all the
worlds one contact buffer: naconmax is 64 slots a world
(same_policy.CONTACTS_PER_WORLD), at least make()'s 2000. Compilation and
one warm-up run are timed apart and left out of the rate.

Meta-World runs its own MT1 environment (Meta-World/MT1, which make_mt_envs
builds) in Gymnasium's vector environments, with Meta-World's same-step
auto-reset: "sync" steps every copy in one process (one core); "async" runs
one process per copy, so it takes at most as many copies as the process
has physical cores (others are skipped, and say so).

With --resume, a rerun after an interruption (a shared card's fault)
measures only the rows --out does not hold yet for this commit; without it
every row is measured again and appended.

Each row is one JSON line: the rate from the median of --repeats timed
runs, the cores the side kept busy over them (cores_used: CPU seconds of
the process and its workers over wall seconds), with the host, the CPU model
and core count, the device, the commit and the libraries' versions. A
checkout with any change, an untracked file included, is refused: the
recorded commit must be the code that ran.

    python tools/speed.py --task reach-v3 --envs 1 256 4096 --side mjx
    JAX_PLATFORMS=cpu python tools/speed.py --task reach-v3 --envs 1 16 \
        --side sync async --out speed.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import statistics
import subprocess
import time

from curves import EPISODE_STEPS

SIDES = ("mjx", "sync", "async")
LABELS = {
    "mjx": "metaworld-mjx",
    "sync": "metaworld (sync)",
    "async": "metaworld (async)",
}
# What makes a row: a rerun with --resume skips the rows --out holds for these.
ROW = ("commit", "side", "task", "n_envs", "steps", "repeats", "seed")


def cpu_ids(listing: str) -> set[int]:
    """'0-2,96' -> {0, 1, 2, 96}, the format of Linux's CPU lists."""
    ids: set[int] = set()
    for part in filter(None, listing.strip().split(",")):
        low, _, high = part.partition("-")
        ids.update(range(int(low), int(high or low) + 1))
    return ids


def cpu() -> dict:
    """The CPU model and what this process may run on: hardware threads and
    the physical cores they belong to (SMT siblings counted once)."""
    model = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as info:
            model = next(
                line.split(":", 1)[1].strip()
                for line in info
                if line.startswith("model name")
            )
    except (OSError, StopIteration):
        pass
    if not hasattr(os, "sched_getaffinity"):  # macOS
        return {"cpu": model, "threads": os.cpu_count(), "cores": os.cpu_count()}
    threads = os.sched_getaffinity(0)
    cores = set()
    for thread in threads:
        path = f"/sys/devices/system/cpu/cpu{thread}/topology/thread_siblings_list"
        try:
            with open(path) as siblings:
                cores.add(min(cpu_ids(siblings.read())))
        except OSError:
            cores.add(thread)
    return {"cpu": model, "threads": len(threads), "cores": len(cores)}


def committed(folder: pathlib.Path = pathlib.Path(__file__).parent) -> str:
    """The commit of folder's checkout, refused (SystemExit) when anything in
    it differs from that commit, untracked files included: same_policy's
    ``git describe --dirty`` misses those, and a run recorded under d5a1bf8
    ran tools that commit did not hold."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=folder, capture_output=True, text=True, check=True
        ).stdout

    if changes := git("status", "--porcelain"):
        raise SystemExit(
            f"commit these before a run, so its commit is its code:\n{changes}"
        )
    return git("rev-parse", "--short=12", "HEAD").strip()


def cpu_seconds(workers=()) -> float:
    """CPU seconds so far of this process (all its threads) and of the live
    processes ``workers`` (async's, read from Linux's /proc/PID/stat)."""
    own = os.times()
    total = own.user + own.system
    for pid in workers:
        with open(f"/proc/{pid}/stat") as stat:
            fields = stat.read().rsplit(")", 1)[1].split()
        total += (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    return total


def whole_episodes(steps: int) -> int:
    """--steps as 500-step episodes; anything else refused: a 100-step run
    would reset every 100 steps on one side and never on the other."""
    if steps <= 0 or steps % EPISODE_STEPS:
        raise SystemExit(f"--steps {steps}: a positive multiple of {EPISODE_STEPS}")
    return steps // EPISODE_STEPS


def measured(out: str) -> set[tuple]:
    """The rows out holds (their ROW fields), for --resume."""
    try:
        with open(out) as rows:
            lines = [json.loads(line) for line in rows if line.strip()]
    except FileNotFoundError:
        return set()
    return {tuple(row.get(field) for field in ROW) for row in lines}


def provenance(on_cpu: bool) -> dict:
    """same_policy's record of where a result ran, with the CPU and
    Gymnasium's version; a CPU side's device is the CPU."""
    import gymnasium

    from same_policy import _environment

    row = {
        "commit": committed(),
        **_environment(),
        **cpu(),
        "gymnasium": gymnasium.__version__,
    }
    if on_cpu:
        row.update(device="cpu", device_kind=row["cpu"])
    return row


def mjx_rate(task: str, n_envs: int, steps: int, repeats: int, seed: int) -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from curves import metaworld_goals
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
    from metaworld_mjx.mt_benchmarks import make_env_for_task
    from same_policy import CONTACTS_PER_WORLD

    naconmax = max(SawyerXYZConfig.naconmax, n_envs * CONTACTS_PER_WORLD)
    goals = metaworld_goals(task, seed)  # MT1's 50; goal observed
    env = make_env_for_task(goals[0], SawyerXYZConfig(naconmax=naconmax))
    rand_vecs = jnp.asarray(np.stack([goal.rand_vec for goal in goals]), jnp.float32)
    length = env.config.max_path_length

    def reset_one(key):
        key, draw = jax.random.split(key)
        goal = jax.random.randint(draw, (), 0, len(goals))
        return env.reset(key, rand_vec=rand_vecs[goal])

    reset = jax.vmap(reset_one)

    def one_step(states, key):
        actions = jax.random.uniform(key, (n_envs, env.action_size), minval=-1.0)
        return jax.vmap(env.step)(states, actions), None

    def episode(states, key):
        step_key, reset_key = jax.random.split(key)
        states = jax.lax.scan(one_step, states, jax.random.split(step_key, length))[0]
        # What training reads from the last step, so none of it is optimised away.
        ended = (states.obs, states.reward, states.truncated, states.metrics)
        return reset(jax.random.split(reset_key, n_envs)), ended

    @jax.jit
    def run(states, key):
        return jax.lax.scan(episode, states, jax.random.split(key, steps // length))

    keys = jax.random.split(jax.random.key(seed), repeats + 2)
    start = time.perf_counter()
    states = jax.block_until_ready(jax.jit(reset)(jax.random.split(keys[0], n_envs)))
    compiled = run.lower(states, keys[1]).compile()
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    jax.block_until_ready(compiled(states, keys[1]))
    warmup_seconds = time.perf_counter() - start
    seconds, cpu = [], cpu_seconds()
    for key in keys[2:]:
        start = time.perf_counter()
        jax.block_until_ready(compiled(states, key))
        seconds.append(time.perf_counter() - start)
    return {
        "side": LABELS["mjx"],
        "naconmax": naconmax,
        "compile_seconds": round(compile_seconds, 1),
        "warmup_seconds": round(warmup_seconds, 2),
        "seconds": seconds,
        "cores_used": round((cpu_seconds() - cpu) / sum(seconds), 2),
    }


def metaworld_rate(
    task: str, n_envs: int, steps: int, repeats: int, mode: str, seed: int
) -> dict:
    import gymnasium
    import metaworld  # noqa: F401  (registers Meta-World/MT1)

    options = {"autoreset_mode": gymnasium.vector.AutoresetMode.SAME_STEP}
    if mode == "async":
        # Fresh interpreters: forking a process that holds JAX's threads can hang.
        options["context"] = "spawn"
    start = time.perf_counter()
    environments = gymnasium.make_vec(
        "Meta-World/MT1",
        num_envs=n_envs,
        vectorization_mode=mode,
        vector_kwargs=options,
        env_name=task,
        seed=seed,
    )
    environments.reset(seed=seed)
    setup_seconds = time.perf_counter() - start
    environments.action_space.seed(seed)
    actions = [environments.action_space.sample() for _ in range(steps)]
    workers = [p.pid for p in getattr(environments, "processes", ())]
    seconds, cpu = [], cpu_seconds(workers)
    for _ in range(repeats):
        start = time.perf_counter()
        for action in actions:
            environments.step(action)
        seconds.append(time.perf_counter() - start)
    used = (cpu_seconds(workers) - cpu) / sum(seconds)
    environments.close()
    return {
        "side": LABELS[mode],
        "compile_seconds": 0.0,
        "setup_seconds": round(setup_seconds, 2),  # building the copies, async's spawns
        "seconds": seconds,
        "cores_used": round(used, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", nargs="+", default=["reach-v3"])
    parser.add_argument("--envs", type=int, nargs="+", default=[1, 16, 256, 4096])
    parser.add_argument(
        "--steps", type=int, default=1000, help="steps per environment, whole episodes"
    )
    parser.add_argument("--seed", type=int, default=0, help="MT1's goals, the actions")
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per row")
    parser.add_argument("--side", choices=SIDES, nargs="+", default=["mjx"])
    parser.add_argument("--out", default="speed.jsonl")
    parser.add_argument("--resume", action="store_true", help="skip rows --out holds")
    arguments = parser.parse_args()
    whole_episodes(arguments.steps)
    cores = cpu()["cores"]
    done = measured(arguments.out) if arguments.resume else set()
    for side in arguments.side:
        where = provenance(on_cpu=side != "mjx")
        for task in arguments.task:
            for n_envs in arguments.envs:
                if side == "async" and n_envs > cores:
                    print(f"{task} async {n_envs} envs: skipped, {cores} cores")
                    continue
                timing = (task, n_envs, arguments.steps, arguments.repeats)
                key = (where["commit"], LABELS[side], *timing, arguments.seed)
                if key in done:
                    print(f"{task} {side} {n_envs} envs: in {arguments.out} already")
                    continue
                if side == "mjx":
                    row = mjx_rate(*timing, arguments.seed)
                else:
                    row = metaworld_rate(*timing, side, arguments.seed)
                rate = n_envs * arguments.steps / statistics.median(row["seconds"])
                row.update(
                    task=task,
                    n_envs=n_envs,
                    steps=arguments.steps,
                    repeats=arguments.repeats,
                    seed=arguments.seed,
                    steps_per_second=rate,
                    **where,
                )
                with open(arguments.out, "a") as out:
                    out.write(json.dumps(row) + "\n")
                print(
                    f"{task:24} {row['side']:20} {n_envs:6} envs {rate:12,.0f} steps/s"
                    f" (compile {row['compile_seconds']} s, {row['cores_used']} cores"
                    f" busy) on {row['device_kind']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()

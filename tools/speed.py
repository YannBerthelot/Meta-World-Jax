"""Environment steps per second: Meta-World (C MuJoCo) against metaworld-mjx.

Both sides take uniform random actions in [-1, 1] on Meta-World's MT1 task
(the goal observed, each episode on one of MT1(task, seed)'s 50 goals, drawn
at its reset) and start a new episode when one ends, as training does. No
task terminates and every episode is truncated at 500 steps, so all
environments of a batch end together; --steps is a whole number of
episodes, so each side resets once per 500 steps, as in training, and the
rate counts its resets. They are not the same work on both sides.
Meta-World's reset() runs the task's reset_model twice (its own call, then
Gymnasium's MujocoEnv.reset), each settling the hand for 50 control steps
(_reset_hand): over 1000 steps, 2 resets, 4 reset_model calls and 1,200
do_simulation calls (counted on reach-v3, handle-press-v3, box-close-v3).
metaworld-mjx settles the hand once a reset (hand_reset_steps, 50 control
steps), twice on the tasks that take Meta-World's double reset
(_uses_metaworld_double_reset: door-lock, door-unlock, disassemble,
handle-press, handle-pull, peg-unplug-side): 1,100 control steps over 1000
steps, 1,200 on those (and box-close-v3 one more a reset).

metaworld-mjx runs, on the default JAX device, a jitted scan of a vmapped
step over each episode, followed by a vmapped reset onto a goal drawn from
the same 50 (tools/curves.py's metaworld_goals). MuJoCo Warp gives all the
worlds one contact buffer: naconmax is same_policy.CONTACTS_PER_WORLD slots
a world, at least make()'s 2000. Compilation and one warm-up run are timed
apart and left out of the rate. --without keeps some of metaworld_mjx's
MuJoCo Warp patches off (one set a process: Warp builds its colliders once),
for their cost against the patched step; each row records the patches that
held.

Meta-World runs its own MT1 environment (Meta-World/MT1, which make_mt_envs
builds) in Gymnasium's vector environments, with Meta-World's same-step
auto-reset: "sync" steps every copy in one process (one core); "async" runs
one process per copy, so it takes at most as many copies as the process
has physical cores (others are skipped, and say so).

With --resume, a rerun after an interruption (a shared card's fault)
measures only the rows --out does not hold yet for this commit (ROW: the
fields that make a row); without it every row is measured again and
appended.

Each row is one JSON line: the rate from the median of --repeats timed
runs, the cores the side kept busy over them (cores_used: CPU seconds of
the process and its workers over wall seconds), with the host, the CPU model
and core count, the device, the commit and the libraries' versions. A
checkout with any change, an untracked file included, is refused once,
before the first row (checkout.committed): the recorded commit must be the
code that ran.

    python tools/speed.py --task reach-v3 --envs 1 256 4096 --side mjx
    JAX_PLATFORMS=cpu python tools/speed.py --task reach-v3 --envs 1 16 \
        --side sync async --out speed.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time

from checkout import committed
from curves import EPISODE_STEPS

SIDES = ("mjx", "sync", "async")
LABELS = {
    "mjx": "metaworld-mjx",
    "sync": "metaworld (sync)",
    "async": "metaworld (async)",
}
# What makes a row: a rerun with --resume skips the rows --out holds for these.
ROW = (
    "commit",
    "side",
    "task",
    "n_envs",
    "steps",
    "repeats",
    "seed",
    "without",
    "deterministic",
)
# metaworld_mjx's MuJoCo Warp patches (docs/differences.md): module, entry point.
PATCHES = {
    "cylinder_edge": ("warp_cylinder_edge", "patch_warp_cylinder_edge"),
    "flush": ("warp_flush", "patch_warp_flush_contacts"),
}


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


def row_key(row: dict) -> tuple:
    """What identifies a row for --resume: its ROW fields."""
    return tuple(row.get(field) for field in ROW)


def measured(out: str) -> set[tuple]:
    """The rows out holds (their ROW fields), for --resume."""
    try:
        with open(out) as rows:
            lines = [json.loads(line) for line in rows if line.strip()]
    except FileNotFoundError:
        return set()
    return {row_key(row) for row in lines}


def provenance() -> dict:
    """same_policy's record of where a result ran, with the CPU and
    Gymnasium's version, taken once a run."""
    import gymnasium

    from same_policy import _environment

    return {
        "commit": committed(),
        **_environment(),
        **cpu(),
        "gymnasium": gymnasium.__version__,
    }


def withhold(names) -> None:
    """Keeps the named patches off in this process: each entry point answers
    that it does not hold, as on an unchecked MuJoCo release, wherever
    metaworld_mjx holds it. Before
    the first environment."""
    import importlib
    import sys

    for module, _ in PATCHES.values():
        importlib.import_module(f"metaworld_mjx.{module}")
    for name in names:
        module, entry = PATCHES[name]
        original = getattr(sys.modules[f"metaworld_mjx.{module}"], entry)
        for loaded, holder in list(sys.modules.items()):
            if loaded.startswith("metaworld_mjx"):
                for attribute, value in list(vars(holder).items()):
                    if value is original:
                        setattr(holder, attribute, lambda: False)


def patches_held() -> list[str]:
    """The patches that held in this process (each module's ``_applied``)."""
    import sys

    return sorted(
        name
        for name, (module, _) in PATCHES.items()
        if getattr(sys.modules.get(f"metaworld_mjx.{module}"), "_applied", False)
    )


def mjx_rate(
    task: str, n_envs: int, steps: int, repeats: int, seed: int, deterministic: bool
) -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from curves import metaworld_goals
    from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig
    from metaworld_mjx.mt_benchmarks import make_env_for_task
    from same_policy import CONTACTS_PER_WORLD

    naconmax = max(SawyerXYZConfig.naconmax, n_envs * CONTACTS_PER_WORLD)
    goals = metaworld_goals(task, seed)  # MT1's 50; goal observed
    env = make_env_for_task(
        goals[0], SawyerXYZConfig(naconmax=naconmax, deterministic=deterministic)
    )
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
        "patches": patches_held(),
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
    parser.add_argument(
        "--without", nargs="+", choices=PATCHES, default=[], help="patches kept off"
    )
    parser.add_argument(
        "--deterministic", action="store_true", help="MuJoCo Warp's deterministic mode"
    )
    arguments = parser.parse_args()
    whole_episodes(arguments.steps)
    if (arguments.without or arguments.deterministic) and arguments.side != ["mjx"]:
        parser.error("--without and --deterministic are metaworld-mjx's: --side mjx")
    without = ",".join(sorted(arguments.without))
    if without:
        withhold(arguments.without)
    cores = cpu()["cores"]
    done = measured(arguments.out) if arguments.resume else set()
    where = provenance()
    for side in arguments.side:
        device = {} if side == "mjx" else {"device": "cpu", "device_kind": where["cpu"]}
        for task in arguments.task:
            for n_envs in arguments.envs:
                if side == "async" and n_envs > cores:
                    print(f"{task} async {n_envs} envs: skipped, {cores} cores")
                    continue
                timing = (task, n_envs, arguments.steps, arguments.repeats)
                fields = dict(zip(ROW, (where["commit"], LABELS[side], *timing)))
                fields.update(
                    seed=arguments.seed,
                    without=without,
                    deterministic=arguments.deterministic,
                )
                if row_key(fields) in done:
                    print(f"{task} {side} {n_envs} envs: in {arguments.out} already")
                    continue
                if side == "mjx":
                    row = mjx_rate(*timing, arguments.seed, arguments.deterministic)
                else:
                    row = metaworld_rate(*timing, side, arguments.seed)
                rate = n_envs * arguments.steps / statistics.median(row["seconds"])
                row |= {**where, **device, **fields, "steps_per_second": rate}
                with open(arguments.out, "a") as out:
                    out.write(json.dumps(row) + "\n")
                print(
                    f"{task:24} {row['side']:20} {n_envs:6} envs {rate:12,.0f} steps/s"
                    f" (compile {row['compile_seconds']} s, {row['cores_used']} cores"
                    f" busy) on {row['device_kind']}"
                    + (f", without {without}" if without else "")
                    + (", deterministic" if arguments.deterministic else ""),
                    flush=True,
                )


if __name__ == "__main__":
    main()

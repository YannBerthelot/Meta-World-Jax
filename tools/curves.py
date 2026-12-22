"""Learning curves of one Ajax agent on Meta-World's MT1 and on metaworld-mjx.

The same agent (Ajax's, default settings) trains on one MT1 task, on one side:

* "metaworld": Meta-World's own Gymnasium environment,
  ``gymnasium.make("Meta-World/MT1", env_name=TASK, seed=SEED)``, on C MuJoCo,
  stepped in Python (Ajax's GymnasiumEnv), the agent on the CPU; under
  ModelFields, a layer that changes no step but lets Ajax's checkpoint save
  the bodies a reset moves;
* "metaworld-mjx": metaworld_mjx.playground.PlaygroundTask on MuJoCo Warp,
  compiled with the agent, over the same 50 goals (Meta-World's
  ``MT1(TASK, seed=SEED)``): seed SEED of one side is paired with seed SEED
  of the other.

Several metaworld-mjx seeds can share one process and one GPU program
(--seed 0 1 2 3 4 --out "runs/{seed}.jsonl"): Ajax's train(seed=[...]) with
the environment's for_seed hook gives each seed its own 50 goals
(PlaygroundTask.of_seeds). Records stay one file and one row per seed, as when
a seed runs alone; the chunks and the checkpoint are the job's (OUT with the
seed range). Meta-World's side steps in Python, which the hook refuses: one
seed a process there.

Each episode starts on one of the seed's 50 goals, drawn uniformly, and is
truncated at 500 steps. Every --eval-every steps the deterministic policy
plays --eval-episodes fresh 500-step episodes, each on a goal drawn from the
same 50: a record keeps their mean return and their success rate, an episode
succeeding when Meta-World's success flag is set at one of its steps (what
Meta-World's evaluation() counts: it ends an episode at its first success).
The return, unlike that evaluation's, is summed over all 500 steps, also
after a success: evaluation() sums up to the first success, so its returns
are not these. No evaluation stops training at SAC's learning_starts.

The runs use their own venv (tools/curves_venv.sh): Ajax's gymnax caps jax
below 0.12 and gymnasium below 1.4, so it runs jax 0.11.2 and gymnasium
1.3.0 where metaworld-mjx's lock has 0.12.1 and 1.4.0, the physics packages
at the lock's versions. Every record holds the versions it ran on.

The run trains in chunks of --chunk steps (Ajax's split-run contract: a run
checkpointed, restored and resumed is the run never interrupted). After each
chunk the state goes to OUT.ckpt/ and the chunk's record to OUT.chunks.jsonl.
The same command run again after an interruption goes on from the last chunk
saved; a last line cut short (a kill during its write) is dropped, and its
chunk runs again. Once --steps are reached it appends the run's record to
OUT and removes the checkpoints; a run OUT already holds is not run again.
Runs at the same time need OUTs of their own. --max-chunks N stops after N
chunks with exit code 3, "run the same command again" (labd's resume_exit).
Each chunk's record also holds its CPU time, the cores it used on average
(cores_used), its threads and the CPUs it was allowed.

    python tools/curves.py --side metaworld --task reach-v3 --seed 0 \\
        --steps 1000000 --out curves/metaworld-reach-v3-0.jsonl
"""

import argparse
import json
import os
import pathlib
import pickle
import resource
import socket
import subprocess
import sys
import time
from functools import partial

import gymnasium
import numpy as np

from checkout import committed

SIDES = ("metaworld", "metaworld-mjx")
EPISODE_STEPS = 500  # Meta-World's max_path_length, where its TimeLimit truncates


def metaworld_goals(task: str, seed: int) -> list:
    """Meta-World's 50 goals of MT1(task, seed), those ``gymnasium.make(
    "Meta-World/MT1", env_name=task, seed=seed)`` draws episodes from, as
    metaworld-mjx Tasks."""
    import metaworld

    from metaworld_mjx import Task

    data = [pickle.loads(t.data) for t in metaworld.MT1(task, seed=seed).train_tasks]
    return [Task(task, d["rand_vec"], d["partially_observable"]) for d in data]


def metaworld_env(task: str, seed: int):
    import metaworld  # noqa: F401 -- registers Meta-World/MT1

    return gymnasium.make(
        "Meta-World/MT1", env_name=task, seed=seed, max_episode_steps=EPISODE_STEPS
    )


class ModelFields(gymnasium.Wrapper):
    """Meta-World's MT1 environment, holding the model fields its resets
    write as arrays of its own: ``body_pos`` (door-open's door, drawer-open's
    drawer, button-press-topdown's box, peg-insert-side's box, the windows)
    and ``site_pos`` (the goals). They are views of the MjModel. Ajax's
    Gymnasium checkpoint saves the arrays of every layer of a copy and writes
    them back in place, but no model field: without this layer a copy rebuilt
    in a new process keeps the bodies of the reset that built it, not those
    of the episode it resumes. Steps and resets are Meta-World's own."""

    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        model = env.unwrapped.model
        self.body_pos, self.site_pos = model.body_pos, model.site_pos


def _metaworld_with_model_fields(**kwargs) -> gymnasium.Env:
    import metaworld  # noqa: F401 -- registers Meta-World/MT1

    return ModelFields(gymnasium.make("Meta-World/MT1", **kwargs))


# What the "metaworld" side trains on: "Meta-World/MT1" under ModelFields.
TRAINING_ID = "metaworld-mjx-curves/MT1"
if TRAINING_ID not in gymnasium.registry:
    gymnasium.register(TRAINING_ID, entry_point=_metaworld_with_model_fields)


def training_env(side: str, task: str, seeds: list[int]):
    if side == "metaworld":
        from ajax.environments.gymnasium import GymnasiumEnv

        (seed,) = seeds
        return GymnasiumEnv(
            TRAINING_ID, env_name=task, seed=seed, max_episode_steps=EPISODE_STEPS
        )
    from metaworld_mjx.playground import PlaygroundTask

    return PlaygroundTask.of_seeds({s: metaworld_goals(task, s) for s in seeds})


def seed_policy(agent, state, index):
    """The policy of seed number ``index`` of a train call: Ajax's
    agent.policy, on the state without the environment's, which a policy does
    not read. There MuJoCo Warp keeps its contact buffers once for every
    environment and seed, without the seeds' axis, and agent.policy indexes
    every leaf on it; telling those leaves apart by shape would take a buffer
    whose first length is the seed count for a seed axis."""
    collector = state.collector_state.replace(_env_state=None)
    return agent.policy(state.replace(collector_state=collector), index)


def episode_seed(seed: int, step: int, episode: int) -> int:
    """The goal draw of an evaluation's episode: fixed by (seed, step,
    episode), so that a resumed run, whose evaluation is built anew,
    evaluates on the episodes of the run never cut."""
    return int(np.random.SeedSequence([seed, step, episode]).generate_state(1)[0])


class MetaWorldEvaluation:
    """Episodes of Meta-World's MT1 environment, one after another."""

    def __init__(self, task: str, seed: int, episodes: int):
        self.env, self.seed, self.episodes = metaworld_env(task, seed), seed, episodes

    def __call__(self, agent, state, step: int) -> tuple[np.ndarray, np.ndarray]:
        """(returns, successes) of the one seed, shaped (1, episodes)."""
        policy = seed_policy(agent, state, 0)
        returns, successes = np.zeros(self.episodes), np.zeros(self.episodes, bool)
        for episode in range(self.episodes):
            self.env.unwrapped.seed(episode_seed(self.seed, step, episode))
            obs, _ = self.env.reset()  # RandomTaskSelectWrapper draws the goal
            carry = policy.reset(1)
            for _ in range(EPISODE_STEPS):
                action, carry = policy.act(np.asarray(obs, np.float32)[None], carry)
                obs, reward, terminated, truncated, info = self.env.step(
                    np.asarray(action[0])
                )
                returns[episode] += reward
                successes[episode] |= info["success"] >= 1.0
                if terminated or truncated:
                    break
        return returns[None], successes[None]


def mjx_evaluation(agent, env, seeds: list[int], episodes: int):
    """Episodes of env (a PlaygroundTask) side by side, in one program for
    all seeds: seed number i plays its policy on its own goals (for_seed)."""
    import jax
    import jax.numpy as jnp

    # index is static: agent.policy checks it against the seed count in Python.
    @partial(jax.jit, static_argnames="index")
    def run(state, key, index, seed):
        task = env.for_seed(seed)
        reset, step = jax.vmap(task.reset), jax.vmap(task.step)
        policy = seed_policy(agent, state, index)

        def body(carry, _):
            env_state, acting, returns, successes = carry
            action, acting = policy.act(env_state.obs, acting)
            env_state = step(env_state, action)
            succeeded = env_state.metrics["success"] >= 1.0
            returns, successes = returns + env_state.reward, successes | succeeded
            return (env_state, acting, returns, successes), None

        start = (
            reset(jax.random.split(key, episodes)),
            policy.reset(episodes),
            jnp.zeros(episodes),
            jnp.zeros(episodes, bool),
        )
        (_, _, returns, successes), _ = jax.lax.scan(
            body, start, None, length=EPISODE_STEPS
        )
        return returns, successes

    def evaluate(agent, state, at: int) -> tuple[np.ndarray, np.ndarray]:
        """(returns, successes) shaped (seeds, episodes); a seed's draws do
        not depend on the seeds it is packed with."""
        keys = [jax.random.fold_in(jax.random.PRNGKey(s), at) for s in seeds]
        played = [
            run(state, k, index=i, seed=jnp.int32(s))
            for i, (s, k) in enumerate(zip(seeds, keys))
        ]
        return tuple(np.stack([np.asarray(p[j]) for p in played]) for j in (0, 1))

    return evaluate


def commit(module, name: str) -> str:
    """The commit distribution ``name`` (module) was loaded from: the one the
    installer recorded for an install from git (direct_url.json: Ajax in the
    learning venv); for an editable install or a source tree, its git
    checkout's, "-dirty" if any file there changed or was added since (git
    describe --dirty misses added files); else its version. A venv inside
    a clone is in that clone's git folder: only an editable install's
    checkout is the package's."""
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        found = distribution(name)
        url = json.loads(found.read_text("direct_url.json") or "{}")
    except PackageNotFoundError:
        found, url = None, {"dir_info": {"editable": True}}
    if "vcs_info" in url:
        return url["vcs_info"]["commit_id"]
    if found is not None and not url.get("dir_info", {}).get("editable"):
        return found.version
    folder = pathlib.Path(module.__file__).resolve().parent

    def git(*arguments: str) -> subprocess.CompletedProcess:
        command = ["git", "-C", str(folder), *arguments]
        return subprocess.run(command, check=False, capture_output=True, text=True)

    head = git("rev-parse", "HEAD")
    if head.returncode:
        return "unknown"
    dirty = git("status", "--porcelain").stdout.strip()
    return head.stdout.strip() + ("-dirty" if dirty else "")


def provenance() -> dict:
    """Where a chunk ran: host, device, commits and versions."""
    from importlib.metadata import version

    import ajax
    import jax

    import metaworld_mjx

    device = jax.devices()[0]
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
    names = [line.split(":", 1)[1].strip() for line in lines if "model name" in line]
    return {
        "host": socket.gethostname(),
        "device": f"{device.platform}:{device.device_kind}",
        "cpu": names[0] if names else "",
        "metaworld_mjx": commit(metaworld_mjx, "metaworld-mjx"),
        "ajax": commit(ajax, "ajax-rl"),
        "versions": {
            p: version(p)
            for p in ("jax", "mujoco", "metaworld", "gymnasium", "warp-lang")
        },
    }


def peak_memory() -> dict:
    import jax

    scale = 2**30 if sys.platform == "darwin" else 2**20  # bytes / KiB
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    stats = jax.devices()[0].memory_stats() or {}
    device = stats.get("peak_bytes_in_use", 0) / 2**30
    return {"rss_gb": round(rss, 3), "device_peak_gb": round(device, 3)}


def cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def cpu_use(cpu_s: float, wall_s: float) -> dict:
    """A chunk's CPU time, the cores it kept busy on average, and the
    process's threads and allowed CPUs at its end (Linux; labd allows a
    job its cpus through systemd's AllowedCPUs)."""
    status = pathlib.Path("/proc/self/status")
    lines = status.read_text().splitlines() if status.exists() else []
    threads = [int(line.split()[1]) for line in lines if line.startswith("Threads:")]
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    return {
        "cpu_s": round(cpu_s, 1),
        "cores_used": round(cpu_s / wall_s, 2),
        "threads": threads[0] if threads else 0,
        "allowed_cpus": allowed,
    }


def read_records(path: pathlib.Path, repair: bool = False) -> list[dict]:
    """The rows of a JSON-lines file, less a last line cut short (a kill
    during its write leaves it without its newline); repair removes it from
    the file."""
    if not path.exists():
        return []
    complete, _, cut = path.read_text().rpartition("\n")
    if cut and repair:
        path.write_text(complete + "\n" if complete else "")
        print(f"{path}: dropped a last line cut short", flush=True)
    return [json.loads(line) for line in complete.splitlines() if line.strip()]


def train(args: argparse.Namespace) -> int:
    import ajax
    from ajax.agents.base import shared_counters
    from ajax.checkpoint import load_checkpoint, save_checkpoint

    if args.steps % args.eval_every or args.chunk % args.eval_every:
        sys.exit("--steps and --chunk must be whole --eval-every intervals")
    committed()  # this checkout is its commit, refused at the start: no training lost
    seeds = args.seed
    if args.side == "metaworld" and len(seeds) != 1:
        sys.exit("Meta-World's side steps in Python: one seed a process")
    if len(seeds) != len(set(seeds)):
        sys.exit(f"--seed repeats a seed: {seeds}")
    if len(seeds) > 1 and "{seed}" not in args.out:
        sys.exit('several seeds need --out with "{seed}": a file for each')
    outs = {s: pathlib.Path(args.out.format(seed=s)) for s in seeds}
    # The job's own files (chunks, checkpoint): one for all its seeds.
    stem = args.out.format(
        seed=f"{min(seeds)}-{max(seeds)}" if len(seeds) > 1 else seeds[0]
    )
    finished = {s: read_records(o, repair=True) for s, o in outs.items()}
    is_done = {
        s: any(
            (r["side"], r["task"], r["seed"]) == (args.side, args.task, s) for r in rows
        )
        for s, rows in finished.items()
    }
    if all(is_done.values()):
        print(f"{list(outs.values())} already hold this run", flush=True)
        return 0
    env = training_env(args.side, args.task, seeds)
    if args.side == "metaworld":
        options = {"env_params": env.default_params}
    else:
        # The replay's rows in pinned host memory, the device holding only each
        # update's batch: same numbers bit for bit (Ajax #619), and GPU runs
        # pack by host RAM, not VRAM (owner, 12-18).
        options = {"replay_on_host": True}
    agent = getattr(ajax, args.agent)(env, **options)
    if agent.n_envs != 1:
        # Meta-World ignores reset(seed): copies built alike draw the same
        # goals in the same order, so n copies would train on one episode n
        # times. The pairing of seeds across sides assumes one copy too.
        sys.exit(f"{args.agent} trains {agent.n_envs} environments; one is paired")
    starts = getattr(agent, "learning_starts", None)
    if starts and starts % args.chunk == 0 and starts < args.steps:
        sys.exit(f"a chunk would end at learning_starts ({starts}): pick another")
    points = range(args.eval_every, args.steps + 1, args.eval_every)
    points = [p for p in points if p != starts]
    if args.side == "metaworld":
        evaluate = MetaWorldEvaluation(args.task, seeds[0], args.eval_episodes)
    else:
        evaluate = mjx_evaluation(agent, env, seeds, args.eval_episodes)
    options = {"total_timesteps": args.steps, "logging_config": None}
    folder, log = pathlib.Path(stem + ".ckpt"), pathlib.Path(stem + ".chunks.jsonl")
    folder.mkdir(parents=True, exist_ok=True)

    def checkpoint(step: int) -> pathlib.Path:
        return folder / f"step-{step}.pkl"

    records = read_records(log, repair=True)
    start = records[-1]["end"] if records else 0
    if start and not checkpoint(start).exists():
        print(f"no checkpoint at {start}: starting again from 0", flush=True)
        records, start = [], 0
        log.unlink()
    print(f"{args.side} {args.task} seeds {seeds}: from step {start}", flush=True)
    done = 0
    while start < args.steps:
        if args.max_chunks and done == args.max_chunks:
            return 3
        end = min(start + args.chunk, args.steps)
        began, cpu = time.time(), cpu_seconds()
        state = (
            load_checkpoint(agent, str(checkpoint(start)), **options) if start else None
        )
        # steps[k], returns[k], success[k]: evaluation k; one value a seed.
        record = {"side": args.side, "task": args.task, "seeds": seeds}
        record.update(start=start, end=end, steps=[], returns=[], success=[])
        record["eval_s"] = 0.0
        at = start
        for stop in [p for p in points if start < p < end] + [end]:
            state, _ = agent.train(
                seed=seeds, n_timesteps=stop - at, initial_state=state, **options
            )
            reached = int(
                shared_counters(state, agent.per_seed_update_counts)["timestep"]
            )
            if reached != stop:
                sys.exit(f"the call ended at step {reached}, not {stop}")
            at = stop
            if stop in points:
                timer = time.time()
                returns, successes = evaluate(agent, state, stop)
                record["eval_s"] += time.time() - timer
                record["steps"].append(stop)
                record["returns"].append(returns.mean(axis=1).tolist())
                record["success"].append(successes.mean(axis=1).tolist())
        temporary = pathlib.Path(str(checkpoint(end)) + ".tmp")
        save_checkpoint(state, str(temporary))
        temporary.replace(checkpoint(end))
        wall = time.time() - began
        record.update(wall_s=wall, **cpu_use(cpu_seconds() - cpu, wall))
        record.update(**peak_memory(), **provenance())
        with log.open("a") as file:
            file.write(json.dumps(record) + "\n")
        records.append(record)
        # Only once the record names the new checkpoint: a run stopped in
        # between resumes from the one its last record names.
        for path in folder.glob("step-*.pkl*"):
            if path != checkpoint(end):
                path.unlink()
        print(
            f"chunk {start}-{end}: {record['wall_s']:.0f} s"
            f" ({record['eval_s']:.0f} s evaluating), return"
            f" {np.round(record['returns'][-1], 1).tolist()}, success"
            f" {np.round(record['success'][-1], 2).tolist()}",
            flush=True,
        )
        start, done = end, done + 1
        del state

    for i, seed in enumerate(seeds):
        if is_done[seed]:
            continue
        # A packed job's time and memory are its own, shared by its seeds.
        row = {
            "agent": args.agent,
            "task": args.task,
            "side": args.side,
            "seed": seed,
            "seeds_in_job": len(seeds),
            "eval_episodes": args.eval_episodes,
            "steps": [x for r in records for x in r["steps"]],
            "returns": [x[i] for r in records for x in r["returns"]],
            "success": [x[i] for r in records for x in r["success"]],
            "wall_s": sum(r["wall_s"] for r in records),
            "eval_s": sum(r["eval_s"] for r in records),
            "cpu_s": sum(r["cpu_s"] for r in records),
            "chunks": len(records),
            "rss_gb": max(r["rss_gb"] for r in records),
            "device_peak_gb": max(r["device_peak_gb"] for r in records),
        }
        # One value each when every chunk ran alike, else every one.
        for field in ("host", "device", "cpu", "metaworld_mjx", "ajax", "versions"):
            values = list(
                {
                    json.dumps(r[field], sort_keys=True): r[field] for r in records
                }.values()
            )
            row[field] = values[0] if len(values) == 1 else values
        with open(outs[seed], "a") as file:
            file.write(json.dumps(row) + "\n")
    for path in folder.glob("step-*.pkl*"):
        path.unlink()
    folder.rmdir()
    log.unlink()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--side", choices=SIDES, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--agent", default="SAC")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=100_000)
    parser.add_argument("--max-chunks", type=int, default=0)
    parser.add_argument("--out", required=True)
    sys.exit(train(parser.parse_args()))


if __name__ == "__main__":
    main()

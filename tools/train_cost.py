"""What training costs, in hours and cores: Ajax's SAC on Meta-World's MT1
and on metaworld-mjx.

Trains Ajax's SAC at its default settings, the learning curves' agent
(tools/curves.py), on one MT1 task and one side, in --chunks calls of
--chunk steps, each resuming the last within one horizon (Ajax's split-run
contract, as long runs are cut). Both sides train on the same task
distribution: seed S trains on MT1(task, seed=S)'s 50 goals, one drawn at
each reset, the goal observed (curves.training_env). No evaluation runs
(``logging_config=None``): a chunk's time is training's alone.

One JSON line per chunk: its wall seconds, hours per 100k steps, and what it
occupied: ``cores_used``, the CPU seconds of the process (all its threads)
over its wall seconds, and ``gpus``. Hours x cores_used (plus GPU hours)
compare the sides like for like; one GPU against one core would not. The
first chunk includes compilation and SAC's learning_starts random steps;
later ones are what a further chunk costs. Each line also records the host,
the CPU and its cores, the device, the commit (a checkout with any change
is refused), Ajax's commit and the libraries' versions.

Sides (curves.SIDES):
- metaworld: Gymnasium's Meta-World/MT1 on C MuJoCo, stepped in Python by
  Ajax's GymnasiumEnv, which steps its n_envs copies one after another in
  this process; run the agent on the CPU (JAX_PLATFORMS=cpu).
- metaworld-mjx: PlaygroundTask on MuJoCo Warp, compiled with the agent, on
  the default JAX device.

Needs Ajax (``ajax-rl[playground]``).

    JAX_PLATFORMS=cpu python tools/train_cost.py --side metaworld --seed 1
    python tools/train_cost.py --side metaworld-mjx --seed 1 --out cost.jsonl
"""

import argparse
import json
import os
import time
from importlib.metadata import distribution

from curves import SIDES, commit, training_env
from speed import cpu_seconds, provenance


def ajax_commit() -> str:
    """The commit Ajax was installed from (pip's direct_url.json), or the
    commit of the checkout it is imported from."""
    import ajax

    url = json.loads(distribution("ajax-rl").read_text("direct_url.json") or "{}")
    return url.get("vcs_info", {}).get("commit_id") or commit(ajax)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--side", choices=SIDES, required=True)
    parser.add_argument("--task", default="reach-v3")
    parser.add_argument("--seed", type=int, required=True, help="MT1's goals, SAC's")
    parser.add_argument("--chunk", type=int, default=50_000)
    parser.add_argument("--chunks", type=int, default=2)
    parser.add_argument("--n-envs", type=int, help="SAC's n_envs (default: Ajax's)")
    parser.add_argument("--out", default="train_cost.jsonl")
    arguments = parser.parse_args()

    import ajax
    import jax

    where = provenance(on_cpu=False)  # the agent's device
    env = training_env(arguments.side, arguments.task, arguments.seed)
    options = (
        {"env_params": env.default_params} if arguments.side == "metaworld" else {}
    )
    if arguments.n_envs:
        options["n_envs"] = arguments.n_envs
    agent = ajax.SAC(env, **options)
    starts = agent.config.get("learning_starts") or 0
    horizon = arguments.chunk * arguments.chunks
    if starts and starts % arguments.chunk == 0 and starts < horizon:
        raise SystemExit(f"a chunk would end at learning_starts ({starts})")
    where.update(
        agent="SAC",
        n_envs=agent.env_args.n_envs,
        learning_starts=starts,
        evaluation="none",
        gpus=int(jax.devices()[0].platform == "gpu"),
        ajax=ajax_commit(),
        xla_flags=os.environ.get("XLA_FLAGS", ""),
    )
    state = None
    for index in range(arguments.chunks):
        cpu, began = cpu_seconds(), time.perf_counter()
        state, _ = agent.train(
            seed=[arguments.seed],
            n_timesteps=arguments.chunk,
            initial_state=state,
            logging_config=None,
            total_timesteps=horizon,
        )
        jax.block_until_ready(state)
        seconds, cpu = time.perf_counter() - began, cpu_seconds() - cpu
        row = {
            "task": arguments.task,
            "side": arguments.side,
            "seed": arguments.seed,
            "chunk": index,
            "start": index * arguments.chunk,
            "end": (index + 1) * arguments.chunk,
            "wall_s": seconds,
            "hours_per_100k": seconds / arguments.chunk * 1e5 / 3600,
            "cpu_s": cpu,
            "cores_used": round(cpu / seconds, 2),
            **where,
        }
        with open(arguments.out, "a") as out:
            out.write(json.dumps(row) + "\n")
        print(
            f"{arguments.task} {arguments.side} seed {arguments.seed} chunk {index}:"
            f" {seconds:,.0f} s, {row['hours_per_100k']:.3f} h per 100k steps,"
            f" {row['cores_used']} cores busy, {where['gpus']} GPU",
            flush=True,
        )


if __name__ == "__main__":
    main()

"""Meta-World against itself with its reset state rounded to float32.

metaworld-mjx runs in float32 and Meta-World in float64, so even a perfect
port starts each episode from a state rounded to float32. How much does that
rounding alone move Meta-World's scripted expert? Both sides here are
Meta-World 3.1.2 on C MuJoCo (float64), with the same frozen reset vectors
(same_policy.py's Meta-World side); one of them rounds the state after each
reset (joint positions and velocities, the mocap's pose) to float32 and
recomputes the first observation. Success rates are compared with a 90%
Newcombe interval and mean returns with a 90% Welch interval, as
same_policy.py and report.py compare Meta-World with the port, and, since
both sides run the same reset vectors, episode by episode ("paired", as
same_policy.py --paired compares the port): the spread seen here is the
floor a float32 port's closed-loop results can be held to.

    python tools/fp_floor.py --task push-back-v3 --episodes 256 --out floor.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from checkout import committed
from same_policy import _environment, metaworld_side, newcombe, paired


def rounded_reset(env) -> np.ndarray:
    """The state after reset, rounded to float32; the first observation again."""
    import mujoco

    data = env.data
    env.set_state(
        data.qpos.astype(np.float32).astype(np.float64),
        data.qvel.astype(np.float32).astype(np.float64),
    )
    data.mocap_pos[:] = data.mocap_pos.astype(np.float32)
    data.mocap_quat[:] = data.mocap_quat.astype(np.float32)
    mujoco.mj_forward(env.model, data)
    env._prev_obs = env._get_curr_obs_combined_no_goal()  # as reset: previous = current
    return env._get_obs()


def welch(a: dict, b: dict, z: float = 1.645) -> tuple[float, float]:
    """90% interval of b's mean return minus a's, relative to a's mean."""
    se = math.sqrt(
        a["return_std"] ** 2 / a["episodes"] + b["return_std"] ** 2 / b["episodes"]
    )
    d = b["return_mean"] - a["return_mean"]
    return (d - z * se) / a["return_mean"], (d + z * se) / a["return_mean"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    arguments = parser.parse_args()
    commit = committed()  # before the run: a refusal costs nothing
    for task in arguments.task:
        start = time.time()
        plain_record, rounded_record = {}, {}
        plain = metaworld_side(
            task,
            arguments.episodes,
            arguments.steps,
            arguments.seed,
            record=plain_record,
        )
        rounded = metaworld_side(
            task,
            arguments.episodes,
            arguments.steps,
            arguments.seed,
            rounded_reset,
            record=rounded_record,
        )
        low, high = newcombe(
            plain["successes"],
            plain["episodes"],
            rounded["successes"],
            rounded["episodes"],
        )
        rlow, rhigh = welch(plain, rounded)
        row = {
            "task": task,
            "commit": commit,
            **_environment(),
            "steps": arguments.steps,
            "seed": arguments.seed,
            "float64": plain,
            "float32_reset": rounded,
            "success_diff_ci90": [round(low, 4), round(high, 4)],
            "return_diff_ci90": [round(rlow, 4), round(rhigh, 4)],
            # Episode by episode (same reset vectors): what the rounding moves.
            "paired": paired(plain_record, rounded_record),
            "seconds": round(time.time() - start, 1),
        }
        print(
            f"{task:28s} success {plain['successes']} -> {rounded['successes']}"
            f" of {plain['episodes']}, return {plain['return_mean']:.0f} ->"
            f" {rounded['return_mean']:.0f} (90% CI {100 * rlow:+.1f}% to {100 * rhigh:+.1f}%)",
            flush=True,
        )
        if arguments.out:
            with open(arguments.out, "a") as handle:
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

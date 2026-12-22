# metaworld-mjx

**Meta-World's v3 tasks in JAX, on MuJoCo Warp.**
Its 50 manipulation tasks, with its own model files, as jittable, vmappable
`reset` and `step`, checked against Meta-World itself.

> **Status: 0.1.0.** Checked on an NVIDIA L40S (commit `310505f`) against
> Meta-World 3.1.2 on all 50 tasks (below). Where the port differs from
> Meta-World, and why: [docs/differences.md](docs/differences.md).

|  |  |
|---|---|
| 🎯 **The same tasks** | Meta-World 3.1.2's model files, byte for byte (a test checks it), and its task code ported to JAX. |
| 🔎 **Auditable** | Forked from MTCWorldMJX 0.4.0, whose source is the first commit, unmodified; every change since is a commit of its own. |
| ✅ **Checked against Meta-World** | From Meta-World's own resets, its scripted experts succeed as often on both sides on all 50 tasks; one step from its own states gives its reward and success (below). |

## Quickstart

```python
import jax
import jax.numpy as jnp
from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig

# All the environments stepped at once share one contact buffer: 96 slots a
# world is 1.5x the most one world was measured to hold.
env = make("pick-place-v3", config=SawyerXYZConfig(naconmax=96 * 1024))
states = jax.vmap(env.reset)(jax.random.split(jax.random.key(0), 1024))
states = jax.jit(jax.vmap(env.step))(states, jnp.zeros((1024, 4)))
assert states.obs.shape == (1024, 39)  # Meta-World's observation layout
```

`states.metrics["success"]` is Meta-World's success flag, `states.truncated`
its 500-step time limit. `SawyerXYZConfig` also gives the goal-visible
observation (`partially_observable=False`, as in the MT benchmarks),
Meta-World's solver settings (`solver_iterations=50, ls_iterations=50`) and
MuJoCo Warp's deterministic mode (`deterministic=True`: a GPU run repeats bit
for bit, at about half the speed). A step that runs out of contact slots
raises rather than drop contacts. `MT10`, `MT50`, `ML10`, `ML45` and a vectorised
environment are in `metaworld_mjx.mt_benchmarks`.

Requires Python 3.11 or later and MuJoCo 4.1 with MuJoCo Warp
(`mujoco-mjx[warp]`), which runs on an NVIDIA GPU (and slowly on a CPU). MJX's pure-JAX physics cannot load the tasks:
it has no collider for a box on a cylinder.

## Same results as Meta-World

Meta-World 3.1.2, on MuJoCo 4.1's C library, is the reference. Each check is a
tool in `tools/` whose raw output is in `docs/data/`; the tables come from
`tools/report.py`. Details and how to rerun: [docs/checks.md](docs/checks.md).

| Check | Result |
|---|---|
| Model files | Meta-World's, byte for byte |
| Reward helpers (`tolerance`, `hamacher_product`, ...) | Meta-World's values to 1e-12 |
| Meta-World's scripted expert from Meta-World's own reset draws, 256 episodes a task, all 50 tasks, 90% intervals of the paired difference | success equivalent within ±5 points on all 50; return within ±5% on 48, and on the other 2 (push-back-v3, sweep-into-v3) the interval contains zero |
| Same, each side drawing its own resets | success equivalent on 44, not shown on 4, different on 2 (box-close-v3 3 points lower, hand-insert-v3 3 points higher; the paired intervals are within ±1 point); return equivalent on 40, not shown on 9, different on 1 |
| One step from Meta-World's states along its expert, all 50 tasks, 25,000 states | success flag disagrees in 0 of 25,000; observation within 2.0e-3; reward gap 8.5e-8 at the median |
| SAC trained from scratch, 10 MT10 tasks, 1,000,000 steps, 5 seeds a side (stage 1 of 2) | return within ±5% on 3, outside on none, undecided on 7 at 5 seeds; success alike where SAC solves the task; stage 2 sized from this spread |
| Tests on an NVIDIA L40S | 587 passed, 0 failed |

Where it still departs from Meta-World, and why:
[docs/differences.md](docs/differences.md). In short: MuJoCo Warp runs in
float32 where C MuJoCo runs in float64, and a few contacts that C 4.1 finds
at overlaps of a nanometre or less are out of float32's reach; two patches to
MuJoCo Warp and three changes to the tasks' models or resets bring the rest
back to C's results. Warp on a GPU does not repeat itself run to run unless
`deterministic=True`. Meta-World's own results move with its MuJoCo version
(its expert's return by 10% or more on 6 tasks between C 3.10 and 4.1), so
state which one you compare with.

## Speed

On one NVIDIA L40S, 4,096 environments step 210,000 to 546,000 times a
second (median over 13 tasks: 28 times Meta-World's best, 32 processes on 32
CPU cores); in deterministic mode 134,000 to 229,000. One environment alone
is slower than Meta-World's single process. Ajax's SAC trains about 3 times
faster in wall-clock time on about a quarter of the CPU cores.
[docs/checks.md](docs/checks.md) has the tables.

## Provenance and citing

metaworld-mjx is a fork of [MTCWorldMJX](https://pypi.org/project/MTCWorldMJX/0.4.0/)
0.4.0 (Apache-2.0), made from its PyPI source distribution, whose upstream
repository could not be reached. `NOTICE` records the distribution's hash.
Changes since, each its own commit: places fixed where the port departed from
Meta-World (task code, resets, MuJoCo Warp's contacts and weld, the benchmark
classes; listed in [CHANGELOG.md](CHANGELOG.md)), the model files restored to
Meta-World's, Continual World left out, and checks written from scratch
against Meta-World.

Cite the exact version you used, and Meta-World and MTCWorldMJX with it
(`CITATION.cff`).

## Development

```bash
uv sync
uv run pytest
uv run python tools/one_step.py --task pick-place-v3
uv run python tools/same_policy.py --task pick-place-v3 --episodes 64
```

Meta-World (pinned to 3.1.2) is the tests' oracle, never a runtime
dependency. `uv sync --group playground` adds PlaygroundTask's library
(mujoco_playground, brax), for its tests and the tools that train or roll
out through it. Without a GPU, `JAX_PLATFORMS=cpu` runs everything on MuJoCo
Warp's CPU backend.

## Licence

Apache-2.0 (`LICENSE`, `NOTICE`). The model files in
`src/metaworld_mjx/assets/` are Meta-World's, MIT (`LICENSES/MetaWorld.txt`).

---

This is neither a Farama Foundation project nor an MTCWorldMJX release.

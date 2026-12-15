# metaworld-mjx

**Meta-World's v3 tasks in JAX, on MuJoCo Warp.**
Its 50 manipulation tasks, with its own model files, as jittable, vmappable
`reset` and `step`, checked against Meta-World itself.

> **Status: pre-release (0.1.0.dev0).** Checked on a CPU only (MuJoCo Warp's
> CPU backend); runs on an NVIDIA GPU are next. Two differences from
> Meta-World are still open: read [docs/differences.md](docs/differences.md)
> before you report results from this package.

|  |  |
|---|---|
| 🎯 **The same tasks** | Meta-World 3.1.2's model files, byte for byte (a test checks it), and its task code ported to JAX. |
| 🔎 **Auditable** | Forked from MTCWorldMJX 0.4.0, whose source is the first commit, unmodified; every change since is a commit of its own. |
| ✅ **Checked against Meta-World** | Its scripted experts succeed as often on both sides; one step from its own states gives its reward and success (below). |

## Quickstart

```python
import jax
import jax.numpy as jnp
from metaworld_mjx import make

env = make("pick-place-v3")
states = jax.vmap(env.reset)(jax.random.split(jax.random.key(0), 1024))
states = jax.jit(jax.vmap(env.step))(states, jnp.zeros((1024, 4)))
states.obs.shape  # (1024, 39), Meta-World's observation layout
```

`states.metrics["success"]` is Meta-World's success flag, `states.truncated`
its 500-step time limit. Pass `make(name, config=SawyerXYZConfig(...))` for
the goal-visible observation (`partially_observable=False`, as in the MT
benchmarks) or Meta-World's solver settings (`solver_iterations=50,
ls_iterations=50`). `MT10`, `MT50`, `ML10`, `ML45` and a vectorised
environment are in `metaworld_mjx.mt_benchmarks`.

Requires MuJoCo 3.10 with MuJoCo Warp (`mujoco-mjx[warp]`), which runs on an
NVIDIA GPU (and slowly on a CPU). MJX's pure-JAX physics cannot load the tasks:
it has no collider for a box on a cylinder.

## Same results as Meta-World

Meta-World 3.1.2, on MuJoCo's C library, is the reference. Each check is a
tool in `tools/` whose raw output is in `docs/data/`; the tables come from
`tools/report.py`. Details and how to rerun: [docs/checks.md](docs/checks.md).

| Check | Result |
|---|---|
| Model files | Meta-World's, byte for byte |
| Reward helpers (`tolerance`, `hamacher_product`, ...) | Meta-World's values to 1e-12 |
| Meta-World's scripted expert, 64 episodes a side, 12 tasks | success rates equivalent within ±10 points on 9, not shown on 3 (intervals contain zero), different on none |
| One step from Meta-World's states along its expert, all 50 tasks, 1,000 states | success flag agrees in 99% (990); observation within 1.4e-2; reward gap 5e-5 at the median |

Where it still departs from Meta-World, and why:
[docs/differences.md](docs/differences.md). In short: grasps of cylindrical
objects sit about 5 mm tighter (MuJoCo Warp gives a box on a cylinder one
contact where C MuJoCo gives four), and returns over whole episodes differ on
the grasping tasks (push −11%, peg-insert-side −15%, stick-push +45%) with the
same success; stick-push's success uses a distance test where Meta-World uses
contacts; and dial-turn's expert succeeds later.

## Provenance and citing

metaworld-mjx is a fork of [MTCWorldMJX](https://pypi.org/project/MTCWorldMJX/0.4.0/)
0.4.0 (Apache-2.0), made from its PyPI source distribution, whose upstream
repository could not be reached. `NOTICE` records the distribution's hash.
Changes since, each its own commit: five places fixed where the port departed
from Meta-World (assembly's and soccer's success, the pads' positions in six
rewards, objects' quaternion sign, the stick's orientation in two tasks), the
model files restored to Meta-World's, Continual World left out, and checks
written from scratch against Meta-World.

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

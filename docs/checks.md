# How it is checked

Meta-World 3.1.2, on MuJoCo's C library (MuJoCo 4.1, float64, CPU), is the
reference. metaworld-mjx runs on MuJoCo Warp 4.1, float32, on an NVIDIA GPU.
The reference moved with this recheck: the previous one ran Meta-World on C
MuJoCo 3.10, and Meta-World's own results change with the C release (the
MuJoCo-version section below). A table that sets a 3.10 number beside a 4.1
number therefore moves for two reasons, the port's and the oracle's. Every
number below comes from a tool in `tools/` (raw rows in `docs/data/`, tables
from `tools/report.py` where it applies) or from a test in `tests/`.

**Where this ran.** The full recheck is at commit `9c522e7`, on bob: one
NVIDIA L40S for MuJoCo Warp, C MuJoCo on the CPU, JAX 0.12.1, warp-lang
1.19.0, MuJoCo 4.1.0, Meta-World 3.1.2 (which pins MuJoCo 3.3.0; the checks
run it on 4.1 with the repository's dependency override). The "3.10"
columns are the previous recheck at `973aff4` (JAX 0.12.1, warp-lang 1.13.0,
MuJoCo 3.10.0); its paired expert and float32 floor are at `5fc93d8`. The task
trace, the reset sequence, the islands check, the 64-draw reset survey and
the run-to-run checks ran on 4.1 at `f849761` (the GPU deterministic rows at
`f677f73`, which only fixes the measuring script).
The speed section is at `c822522`, on 4.1. The raw rows record their commit,
device and versions.

## How to read the verdicts

Each task gets a 90% interval, and each interval a verdict:

- **equivalent**: the whole interval lies within the margin (±5 points for
  success rates, ±5% of Meta-World's mean for returns): two one-sided tests at
  5% each;
- **different**: the interval excludes 0;
- **no difference found**: the interval contains 0 but is wider than the
  margin. This is not evidence of equality.

An interval inside the margin that excludes 0 still counts as equivalent: the
difference is real but smaller than the margin.

With 50 tasks, about 5 intervals at 90% will exclude the true value by chance
alone, even for a port that matched Meta-World exactly. A lone "different" is
therefore not a finding by itself. Read it with the one-step gaps (does a
single step already disagree?), Meta-World's own spread on that task (the
MuJoCo-version section below) and the float32 noise floor (below).

The margins were fixed in `tools/report.py` before the rows were read. ±5% is
the margin gymnasium-mjx uses for its learning curves; its same-policy check
uses ±2%. With 256 episodes a side, ±5 points is within reach of a success
rate near 100%; at a rate near 0.88 it takes about 230 episodes.

## The test suite

On bob's GPU at `310505f`: **587 passed, 25 skipped, 0 failed**, in 52
minutes (no log file is kept). At `9c522e7` it was 582 passed, 25 skipped, 5
failed; both causes are fixed (listed after the contracts below). The 3.10
recheck at `973aff4`: 556 passed, 23 skipped, 0 failed, in 47 minutes. By
contract:

- **Model files** (`tests/test_assets.py`): every file under `assets/` has
  the same SHA-256 as Meta-World 3.1.2's.
- **Names** (`tests/test_names.py`): every geom, site, body and joint a task
  looks up exists in its model (a missing name reads index -1, silently).
- **Reward helpers** (`tests/test_reward_utils.py`): `tolerance`,
  `hamacher_product` and `rect_prism_tolerance` give Meta-World's values to
  1e-12 on random inputs, in float64.
- **Quaternions** (`tests/test_quaternions.py`): matrix to quaternion gives
  SciPy's, sign included, to 2e-6.
- **Goals** (`tests/test_goal_observation.py`, `tests/test_task_trace.py`): the
  50 tasks' goal bounds equal Meta-World's to 1e-6, and the port's reset draws
  are compared with Meta-World's.
- **Rewards from Meta-World's states** (`tests/test_one_step.py`,
  `test_pick_out_of_hole.py`, `test_button_press_topdown_rewards.py`).
- **Resets** (`test_reset_sequence.py`, `test_disassemble_reset.py`,
  `test_door_lock_reset.py`, `test_handle_reset.py`, `test_static_geoms.py`,
  `test_goal_sites.py`): the port's reset against Meta-World's second reset,
  fixed geometry after reset, goal sites.
- **The Warp patches and colliders** (`test_warp_flush.py`,
  `test_warp_cylinder_edge.py`, `test_flush_table_contacts.py`,
  `test_warp_multiccd.py`, `test_warp_gjk_phase.py`, `test_warp_boxbox.py`,
  `test_warp_margins.py`, `test_warp_weld.py`): contacts and weld rows against
  C MuJoCo 4.1's, pose by pose. On 4.1 two patches remain (`warp_flush`,
  `warp_cylinder_edge`); for the five deleted ones the tests now hold Warp 4.1
  itself to C 4.1. Each remaining patch's commit says its test fails with the
  patch off.
- **MT and ML benchmarks** (`tests/test_mt_benchmarks.py`): task lists and
  order, goal draws, the task drawn at autoreset, `final_obs`, against
  Meta-World's.

One test only fails on a GPU: the fixed-geometry check on 8 vmapped resets
(`test_static_geoms.py`), which catches the TF32 rounding fixed in c5fc753. A
CPU run passes it either way, so CPU CI cannot see that bug.

**The 5 failures at `9c522e7`, fixed by `310505f`.**

- `test_goal_sites.py`, push-v3 and push-wall-v3: the goal site's height is
  5.7e-6 m off, against a bound of 1e-6 m. Push's goal z is the puck's resting
  height, which the port calibrates with a C MuJoCo settle. That settle ran on
  the package's model, native CCD off for Warp; on C 4.1 the flag moves the
  puck. Fixed in 93593db (branch fix/push-calibration-c-model), which settles
  Meta-World's own model: these tests pass there on the CPU.
- `test_model_diff.py`, push-v3 and push-wall-v3: the same goal site; the
  model diff below shows it.
- `test_task_trace.py`, peg-insert-side-v3: `peg_head_pos_init` is 1.01e-5 off
  Meta-World's, against a bound of 1e-5. Meta-World reads it after the reset's
  hand settle, in which the peg drops onto the table. In C 4.1 the friction
  along x then grows about 20-fold a substep from rounding level and slides
  the peg 1.01e-5 m; C 3.10, with the same model and options, slides it 8e-9 m,
  as Warp does. Fixed on branch fix/peg-head-c-calibration: the head is
  calibrated with C at construction, as push's puck is.

## One step from Meta-World's states

`tools/one_step.py`, `docs/data/one-step-gpu-9c522e7.jsonl`. Meta-World's
scripted expert runs fully observable from a frozen reset vector. Every 10th
step of 500, in 10 episodes a task, its state (joint positions and velocities,
the mocap target, the solver's warm start, the previous observation) is
copied into metaworld-mjx, after metaworld-mjx's reset from the same vector,
and both take the expert's action once. That is 500 states a task and 25,000
a solver setting; many have contacts (grasps, pushes, insertions). Both
solver settings were run; the numbers below are `default` (`make()`'s 6
Newton and 6 line-search iterations), and `metaworld` (50 and 50) gives the
same figures to the digits shown, bar the median reward gap
(8.7e-8 against 8.5e-8).

Over the 25,000 states, against the previous recheck on 3.10 at `973aff4`
(same tool, same seeds; Meta-World's side moved from C 3.10 to C 4.1):

| | `973aff4` (3.10) | `9c522e7` (4.1) |
|---|---:|---:|
| Success flag disagrees, states of 25,000 | 1 (pick-out-of-hole-v3) | 0 |
| Largest hand gap, m | 1.7e-3 (door-unlock-v3) | 1.8e-3 (button-press-wall-v3) |
| Largest objects gap, observation units | 3.0e-3 (coffee-pull-v3) | 2.0e-3 (coffee-push-v3) |
| Reward gap, median over tasks of the task's median | 7.6e-8 | 8.5e-8 |
| Largest single reward gap | 2.9 (bin-picking-v3) | 2.9 (bin-picking-v3) |
| Reset, first observation, median over tasks of the task's largest gap | 2.0e-7 | 1.9e-7 |

The reset's largest gap is on disassemble-v3 (6.7e-3; 0.56 on 3.10):
Meta-World's second reset leaves the peg knocking the nut, and float32 Warp
knocks it a little differently (reset section below). The next largest are
1.2e-4 (coffee-push-v3, coffee-pull-v3) and 8.3e-5 (drawer-open-v3,
dial-turn-v3). Three tasks have a single-state reward gap above 0.01:
bin-picking-v3 (2.9), button-press-topdown-v3 (0.047), button-press-wall-v3
(0.072); the median of each task's gaps is below 1e-5 (bin-picking-v3 0,
button-press-topdown-v3 1.6e-6, button-press-wall-v3 2.3e-6). On 3.10 seven
tasks had one, each a state where a small physical difference crossed one of the
reward's thresholds; that reading was not repeated on 4.1.

<details>
<summary>Per task, default solver</summary>

Gaps are the largest over the task's 500 states (observation: per part, in
the observation's units, metres for positions; reward: largest and median, in
reward units); the last column counts success-flag disagreements.

| Task | States | Reset gap | Hand | Gripper | Objects | Reward gap max | median | Success disagrees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| assembly-v3 | 500 | 9e-08 | 3e-07 | 1e-06 | 7e-07 | 4.1e-06 | 0 | 0/500 |
| basketball-v3 | 500 | 8e-08 | 6e-07 | 1e-06 | 1e-04 | 2.4e-05 | 0 | 0/500 |
| bin-picking-v3 | 500 | 6e-08 | 6e-07 | 1e-06 | 2e-05 | 2.9 | 0 | 0/500 |
| box-close-v3 | 500 | 1e-06 | 7e-05 | 4e-05 | 1e-04 | 0.0024 | 1e-06 | 0/500 |
| button-press-topdown-v3 | 500 | 1e-07 | 4e-04 | 4e-06 | 6e-04 | 0.047 | 2e-06 | 0/500 |
| button-press-topdown-wall-v3 | 500 | 1e-07 | 4e-04 | 0e+00 | 5e-04 | 0.0013 | 2e-06 | 0/500 |
| button-press-v3 | 500 | 2e-07 | 3e-04 | 2e-04 | 5e-04 | 0.0011 | 8e-07 | 0/500 |
| button-press-wall-v3 | 500 | 2e-07 | 2e-03 | 4e-03 | 6e-04 | 0.072 | 2e-06 | 0/500 |
| coffee-button-v3 | 500 | 2e-07 | 2e-05 | 1e-05 | 6e-05 | 0.00012 | 6e-07 | 0/500 |
| coffee-pull-v3 | 500 | 1e-04 | 9e-05 | 2e-05 | 7e-04 | 0.0041 | 0 | 0/500 |
| coffee-push-v3 | 500 | 1e-04 | 5e-05 | 7e-06 | 2e-03 | 0.00036 | 0 | 0/500 |
| dial-turn-v3 | 500 | 8e-05 | 5e-06 | 1e-06 | 7e-06 | 7.2e-05 | 2e-06 | 0/500 |
| disassemble-v3 | 500 | 7e-03 | 2e-07 | 1e-06 | 1e-06 | 6.2e-05 | 0 | 0/500 |
| door-close-v3 | 500 | 1e-07 | 4e-04 | 1e-06 | 9e-05 | 1.9e-06 | 0 | 0/500 |
| door-lock-v3 | 500 | 7e-05 | 4e-07 | 0e+00 | 4e-07 | 1.4e-05 | 6e-07 | 0/500 |
| door-open-v3 | 500 | 1e-07 | 7e-07 | 1e-06 | 2e-06 | 1.2e-05 | 0 | 0/500 |
| door-unlock-v3 | 500 | 1e-07 | 5e-04 | 1e-06 | 7e-05 | 0.00061 | 6e-07 | 0/500 |
| drawer-close-v3 | 500 | 1e-07 | 3e-07 | 1e-06 | 7e-08 | 1.1e-05 | 0 | 0/500 |
| drawer-open-v3 | 500 | 8e-05 | 3e-07 | 0e+00 | 1e-07 | 2e-05 | 3e-06 | 0/500 |
| faucet-close-v3 | 500 | 3e-07 | 4e-04 | 3e-04 | 5e-05 | 5.3e-06 | 0 | 0/500 |
| faucet-open-v3 | 500 | 6e-05 | 3e-07 | 1e-06 | 1e-07 | 5e-06 | 0 | 0/500 |
| hammer-v3 | 500 | 2e-07 | 1e-06 | 1e-06 | 4e-05 | 0.00019 | 5e-07 | 0/500 |
| hand-insert-v3 | 500 | 2e-07 | 3e-05 | 1e-06 | 5e-05 | 0.0012 | 0 | 0/500 |
| handle-press-side-v3 | 500 | 3e-07 | 2e-06 | 1e-06 | 4e-07 | 5e-06 | 6e-07 | 0/500 |
| handle-press-v3 | 500 | 8e-05 | 4e-06 | 0e+00 | 1e-06 | 0.0013 | 1e-06 | 0/500 |
| handle-pull-side-v3 | 500 | 4e-05 | 3e-07 | 1e-06 | 1e-07 | 2.3e-05 | 4e-07 | 0/500 |
| handle-pull-v3 | 500 | 8e-05 | 3e-06 | 1e-06 | 3e-06 | 2.2e-05 | 0 | 0/500 |
| lever-pull-v3 | 500 | 6e-05 | 4e-04 | 2e-04 | 3e-04 | 0.00017 | 9e-07 | 0/500 |
| peg-insert-side-v3 | 500 | 2e-07 | 4e-05 | 4e-06 | 3e-05 | 6.1e-05 | 0 | 0/500 |
| peg-unplug-side-v3 | 500 | 1e-07 | 1e-05 | 1e-06 | 3e-04 | 0.00052 | 9e-07 | 0/500 |
| pick-out-of-hole-v3 | 500 | 2e-07 | 7e-07 | 1e-06 | 1e-04 | 0.00013 | 0 | 0/500 |
| pick-place-v3 | 500 | 4e-05 | 8e-06 | 4e-06 | 5e-04 | 6.6e-06 | 0 | 0/500 |
| pick-place-wall-v3 | 500 | 4e-05 | 5e-05 | 1e-06 | 2e-04 | 4.2e-05 | 0 | 0/500 |
| plate-slide-back-side-v3 | 500 | 1e-07 | 4e-07 | 8e-07 | 1e-07 | 2.3e-06 | 9e-08 | 0/500 |
| plate-slide-back-v3 | 500 | 1e-07 | 3e-07 | 0e+00 | 6e-08 | 3.2e-06 | 5e-07 | 0/500 |
| plate-slide-side-v3 | 500 | 1e-07 | 3e-07 | 9e-07 | 6e-08 | 4.7e-06 | 4e-07 | 0/500 |
| plate-slide-v3 | 500 | 1e-07 | 3e-06 | 0e+00 | 9e-08 | 2.1e-06 | 0 | 0/500 |
| push-back-v3 | 500 | 2e-07 | 2e-05 | 1e-03 | 5e-05 | 0.00029 | 1e-08 | 0/500 |
| push-v3 | 500 | 4e-05 | 2e-04 | 3e-05 | 1e-03 | 0.0015 | 0 | 0/500 |
| push-wall-v3 | 500 | 4e-05 | 4e-07 | 1e-06 | 4e-05 | 4.7e-05 | 0 | 0/500 |
| reach-v3 | 500 | 4e-05 | 3e-07 | 1e-06 | 5e-04 | 1.1e-05 | 0 | 0/500 |
| reach-wall-v3 | 500 | 5e-06 | 3e-07 | 1e-06 | 6e-04 | 9.1e-06 | 0 | 0/500 |
| shelf-place-v3 | 500 | 1e-07 | 8e-05 | 2e-06 | 3e-05 | 0.00032 | 5e-07 | 0/500 |
| soccer-v3 | 500 | 1e-07 | 6e-04 | 2e-05 | 6e-04 | 0.0018 | 2e-07 | 0/500 |
| stick-pull-v3 | 500 | 1e-07 | 4e-06 | 1e-06 | 1e-03 | 2.1e-05 | 8e-08 | 0/500 |
| stick-push-v3 | 500 | 1e-07 | 3e-07 | 6e-06 | 1e-03 | 8.1e-05 | 1e-07 | 0/500 |
| sweep-into-v3 | 500 | 2e-07 | 1e-05 | 1e-05 | 2e-05 | 0.00062 | 1e-06 | 0/500 |
| sweep-v3 | 500 | 1e-07 | 2e-07 | 9e-07 | 1e-06 | 2.8e-05 | 0 | 0/500 |
| window-close-v3 | 500 | 6e-05 | 2e-05 | 1e-06 | 7e-08 | 0.00073 | 1e-06 | 0/500 |
| window-open-v3 | 500 | 6e-05 | 3e-07 | 1e-06 | 5e-08 | 1.3e-05 | 2e-06 | 0/500 |

</details>

## Meta-World's scripted expert, 256 episodes a side

`tools/same_policy.py`, `docs/data/same-policy-gpu-9c522e7.jsonl`. The same
deterministic expert (`metaworld.policies`) runs 256 episodes of 500 steps on
each side, fully observable, from each side's own reset draws (Meta-World's
drawn and frozen, as its benchmarks do), on all 50 tasks and both solver
settings. A success is success at any step, as Meta-World counts it. Each
side draws its own resets here, so these intervals carry the spread between
two sets of 256 resets; the paired comparison below removes it.

**Headline (default solver; 90% intervals, 50 tasks).**

| | `973aff4` (3.10) | `9c522e7` (4.1) |
|---|---:|---:|
| Success equivalent within ±5 points | 45 | **44** |
| Success, no difference found | 5 | 4 |
| Success, different | 0 | **2** |
| Return equivalent within ±5% | 40 | **40** |
| Return, no difference found | 7 | 9 |
| Return, different | 3 | **1** |

The `metaworld` solver (50 and 50) gives 43, 6 and 1 on success (3.10: 45, 5, 0)
and 39 equivalent, 10 no difference found and 1 different on returns (3.10: 39,
8, 3). The two settings differ in three tasks: box-close-v3 is "different" on
success on `default` (248 against 240, -0.064 to -0.0001) and "no difference
found" on `metaworld` (-0.059 to +0.003), shelf-place-v3 is "no difference
found" on success on `metaworld` only (-0.050 to +0.042), and peg-unplug-side-v3
is "no difference found" on returns on `metaworld` only. Otherwise they give the
same verdicts.

Chance alone gives about 5 "different" intervals in 50 tasks at 90%; unpaired
we see 2 on success and 1 on returns (3.10: 0 and 3). The three:

| Task | Measure | Unpaired difference, 90% CI | Paired, same reset vectors | One step from Meta-World's states | Meta-World's own change, C 3.10 to 4.1 |
|---|---|---|---|---|---|
| hand-insert-v3 | success | +0.001 to +0.056 (244 against 251 of 256) | -0.003 to +0.010 (1 gained, 0 lost) | reward gap max 1.2e-3, median 0 | 256 to 244 of 256 |
| box-close-v3 | success | -0.064 to -0.0001 (248 against 240 of 256) | -0.024 to +0.008 (2 gained, 4 lost) | reward gap max 2.4e-3, median 1.3e-6 | 225 to 248 of 256 |
| window-open-v3 | return | -2.9% (-5.6% to -0.3%) | -0.01% to +0.00% | reward gap max 1.3e-5, median 1.9e-6 | -0.7% |

In all three the paired interval is small or inside the margin: from
Meta-World's own resets, the port's expert does what Meta-World's does, and the
unpaired difference is the spread between the two sets of resets. Meta-World's
own result on hand-insert-v3 and box-close-v3 moved by 12 and 23 episodes of 256
between C 3.10 and C 4.1, on the same resets. The two tasks that were
"different" on returns on 3.10 are not now: push-back-v3 is -4.9% (-15.6% to
+5.8%) (3.10: -10.4%) and stick-pull-v3 is -10.2% (-20.7% to +0.3%) (3.10:
-15.1%), both "no difference found". push-back-v3 is still the one task whose
median steps to success differ by more than 4 (90 against 85, both solvers;
3.10: 89 against 84): one step agrees to 2.9e-4 (median 1.3e-8), and success is
255 of 256 on Meta-World's side and 256 on the port's. Paired, its return
interval is -6.93% to +1.35%: not inside ±5%, not different from 0. **Open**,
cause not found.

Where success is "no difference found" (door-open-v3, soccer-v3, stick-pull-v3,
sweep-into-v3 on `default`), the experts succeed 88-97% of the time and 256
episodes do not show ±5 points: the intervals contain 0 and each has one end
0.051 to 0.054 from it (door-open-v3 -0.054 to +0.005; soccer-v3 -0.054 to
+0.039; stick-pull-v3 -0.019 to +0.051; sweep-into-v3 -0.031 to +0.054). Where
returns are "no difference found" (box-close-v3, coffee-push-v3, lever-pull-v3,
plate-slide-back-side-v3, push-back-v3, shelf-place-v3, soccer-v3,
stick-pull-v3, sweep-into-v3), the episodes a side that ±5% would take are 563,
1,341, 378, 428, 1,159, 294, 416, 1,121, 1,473 (the last column of the per-task
table). That is a floor (an interval as wide as the margin); 80% power at a true
difference of 0 needs about 3.2 times as many.

Median steps to first success agree within 4 steps on all but one task,
push-back-v3 (above). disassemble-v3 is 98 against 95 (116 against 125 on 3.10).

<details>
<summary>Before and after, against the 3.10 recheck at <code>973aff4</code> (default solver)</summary>

Same tool, 256 episodes, seed 0, the same goals. Made by comparing the two
files' rows with the verdict rules above. Between the two commits Meta-World's
side moved from C 3.10 to C 4.1 and the port from MuJoCo Warp 3.10 to 4.1: five
Warp patches deleted (Warp 4.1 does what each fixed), `warp_flush` and
`warp_cylinder_edge` added, the plate-slide puck's flush table contacts
excluded, the mocap weld written as MuJoCo 4's 12 values (see CHANGELOG.md
and differences.md). Changes in the Meta-World counts are the oracle's.

| Task | Success, Meta-World / metaworld-mjx (count of 256), 973aff4 → 9c522e7 | Success verdict ±5 points, 973aff4 → 9c522e7 | Return difference, % of Meta-World, 973aff4 → 9c522e7 | Return verdict ±5%, 973aff4 → 9c522e7 | Steps to success, median, Meta-World/metaworld-mjx, 9c522e7 |
|---|---|---|---|---|---|
| assembly-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.0% → +0.0% | equivalent → equivalent | 89.0/89.0 |
| basketball-v3 | 248/245 → 247/245 | equivalent → equivalent | -0.7% → -0.5% | equivalent → equivalent | 91.0/91.0 |
| bin-picking-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.7% → -1.4% | equivalent → equivalent | 123.0/125.0 |
| box-close-v3 | 225/224 → 248/240 | no difference found → different | -0.7% → +1.7% | no difference found → no difference found | 120.0/118.0 |
| button-press-topdown-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.7% → +0.1% | equivalent → equivalent | 66.0/65.0 |
| button-press-topdown-wall-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.1% → -0.7% | equivalent → equivalent | 57.0/57.0 |
| button-press-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.4% → -0.7% | equivalent → equivalent | 63.0/62.0 |
| button-press-wall-v3 | 250/245 → 250/246 | equivalent → equivalent | -0.8% → +1.8% | equivalent → equivalent | 64.0/65.0 |
| coffee-button-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.6% → -0.6% | equivalent → equivalent | 36.0/36.0 |
| coffee-pull-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → -0.0% | equivalent → equivalent | 80.0/79.0 |
| coffee-push-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.8% → +7.8% | no difference found → no difference found | 56.0/56.0 |
| dial-turn-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.5% → -0.3% | equivalent → equivalent | 74.0/73.0 |
| disassemble-v3 | 241/239 → 241/241 | equivalent → equivalent | -0.3% → +0.6% | equivalent → equivalent | 98.0/95.0 |
| door-close-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → +0.1% | equivalent → equivalent | 69.0/68.0 |
| door-lock-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → -0.1% | equivalent → equivalent | 117.0/117.0 |
| door-open-v3 | 249/243 → 249/243 | no difference found → no difference found | -1.5% → -1.4% | equivalent → equivalent | 80.0/80.0 |
| door-unlock-v3 | 256/256 → 256/256 | equivalent → equivalent | +2.2% → -0.1% | equivalent → equivalent | 43.0/43.0 |
| drawer-close-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.0% → +0.0% | equivalent → equivalent | 78.0/78.0 |
| drawer-open-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.0% → +0.0% | equivalent → equivalent | 88.0/88.0 |
| faucet-close-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.3% → -0.5% | equivalent → equivalent | 65.0/65.0 |
| faucet-open-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.3% → -0.4% | equivalent → equivalent | 59.0/59.0 |
| hammer-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.7% → +1.1% | equivalent → equivalent | 65.0/66.0 |
| hand-insert-v3 | 256/256 → 244/251 | equivalent → different | +0.9% → +0.9% | equivalent → equivalent | 58.0/58.0 |
| handle-press-side-v3 | 256/256 → 256/256 | equivalent → equivalent | -1.4% → -2.2% | equivalent → equivalent | 42.0/40.0 |
| handle-press-v3 | 256/256 → 256/256 | equivalent → equivalent | -1.2% → -0.9% | equivalent → equivalent | 29.0/30.0 |
| handle-pull-side-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.4% → -0.5% | equivalent → equivalent | 80.0/80.0 |
| handle-pull-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.1% → -0.1% | equivalent → equivalent | 104.0/104.5 |
| lever-pull-v3 | 256/256 → 256/256 | equivalent → equivalent | -3.4% → -3.9% | no difference found → no difference found | 80.0/81.0 |
| peg-insert-side-v3 | 252/254 → 247/253 | equivalent → equivalent | +0.5% → +2.2% | equivalent → equivalent | 74.0/77.0 |
| peg-unplug-side-v3 | 253/253 → 248/252 | equivalent → equivalent | +0.6% → +0.3% | equivalent → equivalent | 90.5/91.0 |
| pick-out-of-hole-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.1% → -0.1% | equivalent → equivalent | 115.0/116.0 |
| pick-place-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → +0.1% | equivalent → equivalent | 53.0/52.0 |
| pick-place-wall-v3 | 255/256 → 255/256 | equivalent → equivalent | +1.6% → +1.6% | equivalent → equivalent | 86.0/84.0 |
| plate-slide-back-side-v3 | 256/256 → 256/256 | equivalent → equivalent | -5.3% → -5.0% | no difference found → no difference found | 45.5/45.0 |
| plate-slide-back-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → +0.1% | equivalent → equivalent | 54.5/56.0 |
| plate-slide-side-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.2% → +1.0% | equivalent → equivalent | 48.0/48.0 |
| plate-slide-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.2% → +0.0% | equivalent → equivalent | 51.0/51.0 |
| push-back-v3 | 253/253 → 255/256 | equivalent → equivalent | -10.4% → -4.9% | different → no difference found | 90.0/85.0 |
| push-v3 | 256/256 → 256/256 | equivalent → equivalent | +2.1% → +2.6% | equivalent → equivalent | 60.0/60.0 |
| push-wall-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → +0.2% | equivalent → equivalent | 80.0/79.5 |
| reach-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.0% → +0.0% | equivalent → equivalent | 47.0/45.5 |
| reach-wall-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → +0.1% | equivalent → equivalent | 47.0/45.0 |
| shelf-place-v3 | 256/256 → 228/228 | equivalent → equivalent | -2.0% → -1.0% | no difference found → no difference found | 91.0/90.0 |
| soccer-v3 | 228/223 → 228/226 | no difference found → no difference found | -4.3% → -2.3% | no difference found → no difference found | 75.0/71.0 |
| stick-pull-v3 | 238/243 → 239/243 | no difference found → no difference found | -15.1% → -10.2% | different → no difference found | 107.0/106.0 |
| stick-push-v3 | 256/255 → 256/256 | equivalent → equivalent | -0.5% → -0.1% | equivalent → equivalent | 33.0/32.0 |
| sweep-into-v3 | 231/234 → 231/234 | no difference found → no difference found | +7.6% → -8.1% | no difference found → no difference found | 55.0/54.0 |
| sweep-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.0% → +0.0% | equivalent → equivalent | 86.0/86.0 |
| window-close-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.5% → -0.6% | equivalent → equivalent | 80.0/80.0 |
| window-open-v3 | 256/256 → 256/256 | equivalent → equivalent | -2.7% → -2.9% | different → different | 88.0/87.0 |

</details>

<details>
<summary>Per task, default solver: the interval tables</summary>

Returns in percent of Meta-World's mean; "episodes a side for ±5%" is the
floor described above.

| Task | Solver | Success, Meta-World | Success, metaworld-mjx | Difference, 90% CI | Verdict, run's margin | Verdict, ±5 points | Steps to success (median) |
|---|---|---:|---:|---|---|---|---|
| assembly-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 89.0 / 89.0 |
| button-press-wall-v3 | default | 250/256 | 246/256 | -0.04 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 64.0 / 65.0 |
| coffee-pull-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 80.0 / 79.0 |
| door-open-v3 | default | 249/256 | 243/256 | -0.05 to +0.01 | equivalent within ±10 points | no difference found | 80.0 / 80.0 |
| faucet-open-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 59.0 / 59.0 |
| handle-pull-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 104.0 / 104.5 |
| pick-out-of-hole-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 115.0 / 116.0 |
| plate-slide-side-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 48.0 / 48.0 |
| reach-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 47.0 / 45.5 |
| stick-push-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 33.0 / 32.0 |
| basketball-v3 | default | 247/256 | 245/256 | -0.04 to +0.02 | equivalent within ±10 points | equivalent within ±5 points | 91.0 / 91.0 |
| button-press-topdown-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 66.0 / 65.0 |
| disassemble-v3 | default | 241/256 | 241/256 | -0.04 to +0.04 | equivalent within ±10 points | equivalent within ±5 points | 98.0 / 95.0 |
| door-unlock-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 43.0 / 43.0 |
| hammer-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 65.0 / 66.0 |
| hand-insert-v3 | default | 244/256 | 251/256 | +0.00 to +0.06 | equivalent within ±10 points | different | 58.0 / 58.0 |
| pick-place-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 53.0 / 52.0 |
| plate-slide-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 51.0 / 51.0 |
| reach-wall-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 47.0 / 45.0 |
| sweep-into-v3 | default | 231/256 | 234/256 | -0.03 to +0.05 | equivalent within ±10 points | no difference found | 55.0 / 54.0 |
| bin-picking-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 123.0 / 125.0 |
| button-press-topdown-wall-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 57.0 / 57.0 |
| dial-turn-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 74.0 / 73.0 |
| drawer-close-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 78.0 / 78.0 |
| handle-press-side-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 42.0 / 40.0 |
| lever-pull-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 80.0 / 81.0 |
| pick-place-wall-v3 | default | 255/256 | 256/256 | -0.01 to +0.02 | equivalent within ±10 points | equivalent within ±5 points | 86.0 / 84.0 |
| push-back-v3 | default | 255/256 | 256/256 | -0.01 to +0.02 | equivalent within ±10 points | equivalent within ±5 points | 90.0 / 85.0 |
| shelf-place-v3 | default | 228/256 | 228/256 | -0.05 to +0.05 | equivalent within ±10 points | equivalent within ±5 points | 91.0 / 90.0 |
| sweep-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 86.0 / 86.0 |
| box-close-v3 | default | 248/256 | 240/256 | -0.06 to -0.00 | equivalent within ±10 points | different | 120.0 / 118.0 |
| coffee-button-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 36.0 / 36.0 |
| door-close-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 69.0 / 68.0 |
| drawer-open-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 88.0 / 88.0 |
| handle-press-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 29.0 / 30.0 |
| peg-insert-side-v3 | default | 247/256 | 253/256 | +0.00 to +0.05 | equivalent within ±10 points | equivalent within ±5 points | 74.0 / 77.0 |
| plate-slide-back-side-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 45.5 / 45.0 |
| push-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 60.0 / 60.0 |
| soccer-v3 | default | 228/256 | 226/256 | -0.05 to +0.04 | equivalent within ±10 points | no difference found | 75.0 / 71.0 |
| window-close-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 80.0 / 80.0 |
| button-press-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 63.0 / 62.0 |
| coffee-push-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 56.0 / 56.0 |
| door-lock-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 117.0 / 117.0 |
| faucet-close-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 65.0 / 65.0 |
| handle-pull-side-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 80.0 / 80.0 |
| peg-unplug-side-v3 | default | 248/256 | 252/256 | -0.01 to +0.04 | equivalent within ±10 points | equivalent within ±5 points | 90.5 / 91.0 |
| plate-slide-back-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 54.5 / 56.0 |
| push-wall-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 80.0 / 79.5 |
| stick-pull-v3 | default | 239/256 | 243/256 | -0.02 to +0.05 | equivalent within ±10 points | no difference found | 107.0 / 106.0 |
| window-open-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 88.0 / 87.0 |

| Task | Solver | Return, Meta-World (mean, sd) | Return, metaworld-mjx (mean, sd) | Difference, Welch 90% CI | Verdict, ±5% | Episodes a side for ±5% |
|---|---|---:|---:|---|---|---:|
| assembly-v3 | default | 4311, 34 | 4313, 33 | +0.0% (-0.1% to +0.2%) | equivalent within ±5% | 2 |
| button-press-wall-v3 | default | 3685, 403 | 3750, 444 | +1.8% (+0.1% to +3.4%) | equivalent within ±5% | 29 |
| coffee-pull-v3 | default | 4260, 29 | 4260, 29 | -0.0% (-0.1% to +0.1%) | equivalent within ±5% | 2 |
| door-open-v3 | default | 4383, 428 | 4321, 570 | -1.4% (-3.1% to +0.3%) | equivalent within ±5% | 29 |
| faucet-open-v3 | default | 4142, 131 | 4127, 134 | -0.4% (-0.8% to +0.1%) | equivalent within ±5% | 3 |
| handle-pull-v3 | default | 3996, 117 | 3991, 111 | -0.1% (-0.6% to +0.3%) | equivalent within ±5% | 2 |
| pick-out-of-hole-v3 | default | 3928, 39 | 3925, 35 | -0.1% (-0.2% to +0.1%) | equivalent within ±5% | 2 |
| plate-slide-side-v3 | default | 4052, 395 | 4091, 382 | +1.0% (-0.4% to +2.4%) | equivalent within ±5% | 20 |
| reach-v3 | default | 4839, 21 | 4841, 20 | +0.0% (-0.0% to +0.1%) | equivalent within ±5% | 2 |
| stick-push-v3 | default | 834, 19 | 833, 18 | -0.1% (-0.4% to +0.2%) | equivalent within ±5% | 2 |
| basketball-v3 | default | 4075, 820 | 4052, 880 | -0.5% (-3.6% to +2.5%) | equivalent within ±5% | 95 |
| button-press-topdown-v3 | default | 3587, 286 | 3591, 292 | +0.1% (-1.1% to +1.3%) | equivalent within ±5% | 15 |
| disassemble-v3 | default | 3709, 1040 | 3731, 1057 | +0.6% (-3.5% to +4.7%) | equivalent within ±5% | 174 |
| door-unlock-v3 | default | 4402, 91 | 4399, 99 | -0.1% (-0.4% to +0.2%) | equivalent within ±5% | 2 |
| hammer-v3 | default | 2673, 536 | 2704, 529 | +1.1% (-1.8% to +4.0%) | equivalent within ±5% | 86 |
| hand-insert-v3 | default | 4503, 319 | 4544, 228 | +0.9% (+0.0% to +1.8%) | equivalent within ±5% | 9 |
| pick-place-v3 | default | 4537, 30 | 4540, 31 | +0.1% (-0.0% to +0.2%) | equivalent within ±5% | 2 |
| plate-slide-v3 | default | 4610, 14 | 4611, 13 | +0.0% (-0.0% to +0.1%) | equivalent within ±5% | 2 |
| reach-wall-v3 | default | 4802, 38 | 4808, 35 | +0.1% (+0.0% to +0.2%) | equivalent within ±5% | 2 |
| sweep-into-v3 | default | 1708, 1463 | 1570, 1352 | -8.1% (-20.1% to +3.9%) | no difference found | 1473 |
| bin-picking-v3 | default | 3813, 347 | 3760, 418 | -1.4% (-2.9% to +0.1%) | equivalent within ±5% | 23 |
| button-press-topdown-wall-v3 | default | 2140, 59 | 2124, 95 | -0.7% (-1.3% to -0.2%) | equivalent within ±5% | 3 |
| dial-turn-v3 | default | 4062, 107 | 4049, 117 | -0.3% (-0.7% to +0.1%) | equivalent within ±5% | 2 |
| drawer-close-v3 | default | 4248, 25 | 4248, 25 | +0.0% (-0.1% to +0.1%) | equivalent within ±5% | 2 |
| handle-press-side-v3 | default | 1032, 98 | 1009, 89 | -2.2% (-3.5% to -0.8%) | equivalent within ±5% | 18 |
| lever-pull-v3 | default | 844, 375 | 811, 328 | -3.9% (-10.0% to +2.2%) | no difference found | 378 |
| pick-place-wall-v3 | default | 4183, 801 | 4249, 699 | +1.6% (-1.0% to +4.2%) | equivalent within ±5% | 70 |
| push-back-v3 | default | 453, 328 | 431, 335 | -4.9% (-15.6% to +5.8%) | no difference found | 1159 |
| shelf-place-v3 | default | 2516, 921 | 2491, 931 | -1.0% (-6.3% to +4.4%) | no difference found | 294 |
| sweep-v3 | default | 4377, 60 | 4378, 57 | +0.0% (-0.2% to +0.2%) | equivalent within ±5% | 2 |
| box-close-v3 | default | 2678, 1356 | 2724, 1374 | +1.7% (-5.7% to +9.1%) | no difference found | 563 |
| coffee-button-v3 | default | 505, 18 | 503, 18 | -0.6% (-1.1% to -0.0%) | equivalent within ±5% | 3 |
| door-close-v3 | default | 4454, 48 | 4458, 49 | +0.1% (-0.1% to +0.3%) | equivalent within ±5% | 2 |
| drawer-open-v3 | default | 4038, 39 | 4039, 38 | +0.0% (-0.1% to +0.2%) | equivalent within ±5% | 2 |
| handle-press-v3 | default | 1281, 206 | 1270, 226 | -0.9% (-3.3% to +1.6%) | equivalent within ±5% | 62 |
| peg-insert-side-v3 | default | 4164, 783 | 4254, 483 | +2.2% (-0.1% to +4.4%) | equivalent within ±5% | 53 |
| plate-slide-back-side-v3 | default | 1161, 550 | 1103, 480 | -5.0% (-11.4% to +1.5%) | no difference found | 428 |
| push-v3 | default | 4245, 704 | 4353, 538 | +2.6% (+0.4% to +4.7%) | equivalent within ±5% | 48 |
| soccer-v3 | default | 2788, 1250 | 2725, 1192 | -2.3% (-8.6% to +4.1%) | no difference found | 416 |
| window-close-v3 | default | 3635, 104 | 3614, 114 | -0.6% (-1.0% to -0.1%) | equivalent within ±5% | 2 |
| button-press-v3 | default | 439, 15 | 437, 16 | -0.7% (-1.2% to -0.1%) | equivalent within ±5% | 3 |
| coffee-push-v3 | default | 2478, 1964 | 2672, 1936 | +7.8% (-3.6% to +19.3%) | no difference found | 1341 |
| door-lock-v3 | default | 3423, 171 | 3420, 192 | -0.1% (-0.8% to +0.7%) | equivalent within ±5% | 7 |
| faucet-close-v3 | default | 3772, 475 | 3754, 478 | -0.5% (-2.3% to +1.4%) | equivalent within ±5% | 35 |
| handle-pull-side-v3 | default | 3156, 206 | 3142, 189 | -0.5% (-1.4% to +0.5%) | equivalent within ±5% | 9 |
| peg-unplug-side-v3 | default | 1124, 331 | 1128, 320 | +0.3% (-3.9% to +4.5%) | equivalent within ±5% | 182 |
| plate-slide-back-v3 | default | 1147, 79 | 1148, 86 | +0.1% (-0.9% to +1.2%) | equivalent within ±5% | 12 |
| push-wall-v3 | default | 4456, 49 | 4463, 47 | +0.2% (+0.0% to +0.3%) | equivalent within ±5% | 2 |
| stick-pull-v3 | default | 749, 564 | 673, 513 | -10.2% (-20.7% to +0.3%) | no difference found | 1121 |
| window-open-v3 | default | 2164, 392 | 2100, 399 | -2.9% (-5.6% to -0.3%) | different | 73 |

</details>

## Drift: the same actions, open loop

`tools/drift.py`, `docs/data/drift-gpu-9c522e7.jsonl`. The same 500 actions
on both sides from the same reset, 8 episodes a task, with Meta-World's
expert's actions and with uniform random ones in [-1, 1]. The gap is in the
observation's objects part (positions and quaternions) at steps 1, 10, 50,
100 and 500.

| Gap in the objects' observation, median over the 50 tasks of the task's median (largest over tasks) | Step 1 | 10 | 50 | 100 | 500 |
|---|---:|---:|---:|---:|---:|
| Expert actions, `973aff4` (3.10) | 2.5e-8 (1.4e-4) | 2.6e-8 (1.8e-4) | 3.3e-7 (1.2e-2) | 4.9e-6 (2.3e-2) | 4.2e-5 (1.6 soccer-v3) |
| Expert actions, `9c522e7` (4.1) | 2.6e-8 (1.1e-3) | 3.4e-8 (7.9e-5) | 8.1e-7 (1.0e-2) | 2.2e-6 (8.9e-2) | 1.8e-5 (1.6 soccer-v3) |
| Random actions, `973aff4` (3.10) | 2.5e-8 (1.4e-4) | 2.5e-8 (1.8e-4) | 2.9e-8 (1.7e-3) | 2.9e-8 (1.8e-3) | 3.7e-8 (1.4 stick-pull-v3) |
| Random actions, `9c522e7` (4.1) | 2.5e-8 (1.1e-3) | 3.0e-8 (7.9e-5) | 3.5e-8 (1.1e-4) | 3.5e-8 (1.8e-4) | 5.2e-8 (1.6 pick-place-wall-v3) |

Open loop, contacts decide: with expert actions, 13 tasks (12 on 3.10) have an
object that ends up more than 1 cm from Meta-World's at some step (door-lock-v3
422, faucet-open-v3 347, push-v3 175, shelf-place-v3 82, stick-pull-v3 262,
sweep-into-v3 56, box-close-v3 99, button-press-wall-v3 357, coffee-push-v3 462,
faucet-close-v3 410, lever-pull-v3 350, peg-unplug-side-v3 91, soccer-v3 152,
the first step in the earliest episode); with random actions, 9 tasks (11 on
3.10): assembly-v3, pick-place-wall-v3, push-v3, reach-v3, drawer-close-v3,
hammer-v3, push-wall-v3, reach-wall-v3, stick-push-v3. The noise-floor section
below is where to read how much float32 rounding alone moves a result. Successes
under the expert agree in all 8 episodes on all 50 tasks (3.10: 48; push-back-v3
8 against 7, stick-pull-v3 7 against 8), and under random actions on all 50.

<details>
<summary>Per task, both action sources</summary>

Gap = median (max) over the 8 episodes, at the given step; then the first
step at which an object is more than 1 mm and 1 cm away: median over episodes
(earliest).

| Task | Actions | Objects' gap, median (max), at step 1 | 10 | 50 | 100 | 500 | Object > 1 mm, first step: median (earliest) | > 1 cm | Successes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| assembly-v3 | expert | 2e-08 (2e-08) | 3e-08 (3e-08) | 2e-07 (2e-07) | 4e-07 (2e-06) | 3e-05 (9e-05) | never (never) | never (never) | 8 / 8 of 8 |
| assembly-v3 | random | 2e-08 (2e-08) | 2e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (3e-08) | 4e-08 (7e-01) | never (147) | never (228) | 0 / 0 of 8 |
| basketball-v3 | expert | 1e-04 (1e-04) | 1e-06 (1e-06) | 5e-06 (2e-04) | 5e-06 (3e-04) | 9e-06 (3e-04) | never (never) | never (never) | 8 / 8 of 8 |
| basketball-v3 | random | 1e-04 (1e-04) | 1e-06 (1e-06) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (1e-03) | never (never) | never (never) | 0 / 0 of 8 |
| bin-picking-v3 | expert | 2e-08 (6e-08) | 2e-08 (8e-08) | 1e-06 (1e-02) | 1e-05 (9e-04) | 7e-06 (1e-03) | never (111) | never (never) | 8 / 8 of 8 |
| bin-picking-v3 | random | 2e-08 (6e-08) | 2e-08 (8e-08) | 1e-08 (3e-08) | 1e-08 (3e-08) | 1e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| box-close-v3 | expert | 3e-08 (2e-07) | 4e-07 (2e-06) | 2e-04 (3e-04) | 1e-03 (9e-02) | 7e-04 (1e-02) | 115 (82) | never (99) | 8 / 8 of 8 |
| box-close-v3 | random | 3e-08 (1e-07) | 3e-08 (1e-05) | 2e-07 (2e-05) | 2e-07 (2e-05) | 9e-07 (8e-03) | never (132) | never (never) | 0 / 0 of 8 |
| button-press-topdown-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 4e-07 (6e-04) | 3e-08 (8e-05) | 74 (64) | never (never) | 8 / 8 of 8 |
| button-press-topdown-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| button-press-topdown-wall-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-07 (3e-06) | 2e-08 (4e-06) | 63 (57) | never (never) | 8 / 8 of 8 |
| button-press-topdown-wall-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| button-press-v3 | expert | 3e-08 (4e-08) | 2e-08 (3e-08) | 3e-08 (8e-05) | 5e-06 (1e-05) | 3e-06 (2e-05) | 62 (57) | never (never) | 8 / 8 of 8 |
| button-press-v3 | random | 3e-08 (4e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| button-press-wall-v3 | expert | 3e-08 (4e-08) | 2e-08 (3e-08) | 3e-08 (1e-07) | 2e-05 (4e-05) | 4e-04 (6e-03) | 85 (79) | 455 (357) | 8 / 8 of 8 |
| button-press-wall-v3 | random | 3e-08 (4e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| coffee-button-v3 | expert | 3e-08 (5e-08) | 3e-08 (5e-08) | 9e-08 (2e-05) | 2e-06 (2e-05) | 5e-07 (1e-06) | never (never) | never (never) | 8 / 8 of 8 |
| coffee-button-v3 | random | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | never (never) | never (never) | 0 / 0 of 8 |
| coffee-pull-v3 | expert | 1e-07 (2e-07) | 1e-05 (4e-05) | 3e-04 (2e-03) | 7e-04 (4e-03) | 1e-03 (4e-03) | never (never) | never (never) | 8 / 8 of 8 |
| coffee-pull-v3 | random | 1e-07 (2e-07) | 1e-05 (4e-05) | 2e-05 (3e-05) | 2e-05 (3e-05) | 2e-05 (3e-05) | never (never) | never (never) | 0 / 0 of 8 |
| coffee-push-v3 | expert | 1e-07 (2e-07) | 2e-05 (4e-05) | 2e-03 (5e-03) | 2e-03 (5e-03) | 2e-03 (3e-02) | never (435) | never (462) | 8 / 8 of 8 |
| coffee-push-v3 | random | 1e-07 (2e-07) | 2e-05 (3e-05) | 2e-05 (4e-05) | 2e-05 (3e-05) | 2e-05 (3e-05) | never (never) | never (never) | 0 / 0 of 8 |
| dial-turn-v3 | expert | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (1e-07) | 4e-06 (2e-04) | 1e-05 (2e-04) | never (never) | never (never) | 8 / 8 of 8 |
| dial-turn-v3 | random | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | never (never) | never (never) | 0 / 0 of 8 |
| disassemble-v3 | expert | 2e-08 (3e-08) | 2e-08 (1e-07) | 4e-08 (5e-06) | 7e-07 (4e-04) | 6e-06 (4e-04) | never (never) | never (never) | 6 / 6 of 8 |
| disassemble-v3 | random | 2e-08 (3e-08) | 2e-08 (1e-07) | 3e-08 (1e-07) | 4e-08 (1e-07) | 4e-08 (1e-07) | never (never) | never (never) | 0 / 0 of 8 |
| door-close-v3 | expert | 3e-07 (4e-07) | 4e-06 (4e-06) | 1e-06 (1e-05) | 1e-06 (6e-05) | 1e-04 (3e-04) | 347 (166) | never (never) | 8 / 8 of 8 |
| door-close-v3 | random | 3e-07 (4e-07) | 4e-06 (4e-06) | 6e-06 (7e-06) | 6e-06 (7e-06) | 6e-06 (7e-06) | never (never) | never (never) | 0 / 0 of 8 |
| door-lock-v3 | expert | 6e-08 (8e-08) | 6e-08 (8e-08) | 6e-08 (8e-08) | 4e-07 (5e-07) | 3e-02 (2e-01) | 336 (330) | 438 (422) | 8 / 8 of 8 |
| door-lock-v3 | random | 6e-08 (8e-08) | 6e-08 (8e-08) | 6e-08 (7e-06) | 7e-08 (1e-07) | 1e-07 (8e-05) | never (never) | never (never) | 0 / 0 of 8 |
| door-open-v3 | expert | 3e-08 (3e-08) | 3e-08 (3e-08) | 7e-06 (5e-05) | 5e-07 (2e-05) | 6e-07 (2e-06) | never (never) | never (never) | 8 / 8 of 8 |
| door-open-v3 | random | 3e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| door-unlock-v3 | expert | 6e-08 (8e-08) | 6e-08 (8e-08) | 2e-07 (9e-04) | 7e-08 (5e-05) | 2e-05 (6e-05) | never (51) | never (never) | 8 / 8 of 8 |
| door-unlock-v3 | random | 6e-08 (8e-08) | 6e-08 (8e-08) | 7e-08 (5e-05) | 2e-07 (5e-05) | 2e-07 (4e-06) | never (357) | never (never) | 0 / 0 of 8 |
| drawer-close-v3 | expert | 3e-08 (7e-08) | 7e-08 (2e-07) | 8e-08 (3e-07) | 3e-08 (6e-08) | 2e-08 (4e-08) | never (never) | never (never) | 8 / 8 of 8 |
| drawer-close-v3 | random | 3e-08 (9e-08) | 1e-07 (2e-07) | 2e-07 (6e-07) | 3e-07 (1e-06) | 8e-07 (1e-02) | never (389) | never (442) | 2 / 2 of 8 |
| drawer-open-v3 | expert | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 7e-08 (6e-07) | 2e-08 (5e-08) | never (never) | never (never) | 8 / 8 of 8 |
| drawer-open-v3 | random | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | never (never) | never (never) | 0 / 0 of 8 |
| faucet-close-v3 | expert | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (1e-07) | 3e-08 (7e-08) | 9e-06 (2e-03) | 417 (151) | never (410) | 8 / 8 of 8 |
| faucet-close-v3 | random | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | never (never) | never (never) | 0 / 0 of 8 |
| faucet-open-v3 | expert | 2e-08 (4e-08) | 2e-08 (4e-08) | 5e-08 (1e-07) | 2e-08 (2e-07) | 2e-03 (3e-01) | never (219) | never (347) | 8 / 8 of 8 |
| faucet-open-v3 | random | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | never (never) | never (never) | 0 / 0 of 8 |
| hammer-v3 | expert | 5e-08 (5e-08) | 5e-07 (5e-07) | 9e-07 (3e-03) | 1e-04 (8e-03) | 3e-04 (4e-03) | never (61) | never (never) | 8 / 8 of 8 |
| hammer-v3 | random | 5e-08 (5e-08) | 5e-07 (5e-07) | 4e-07 (2e-05) | 4e-07 (2e-04) | 5e-06 (7e-03) | never (174) | never (401) | 0 / 0 of 8 |
| hand-insert-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 4e-05 (3e-04) | 1e-04 (4e-04) | 1e-04 (4e-04) | never (never) | never (never) | 8 / 8 of 8 |
| hand-insert-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 9e-08 (8e-06) | 1e-07 (8e-06) | 1e-07 (5e-04) | never (never) | never (never) | 0 / 0 of 8 |
| handle-press-side-v3 | expert | 3e-08 (8e-08) | 3e-08 (9e-08) | 2e-07 (8e-06) | 2e-07 (2e-06) | 2e-07 (3e-07) | never (never) | never (never) | 8 / 8 of 8 |
| handle-press-side-v3 | random | 2e-08 (4e-08) | 2e-08 (4e-08) | 4e-08 (5e-06) | 4e-08 (5e-06) | 1e-07 (6e-06) | never (never) | never (never) | 1 / 1 of 8 |
| handle-press-v3 | expert | 3e-08 (8e-07) | 1e-07 (1e-05) | 3e-07 (1e-06) | 1e-07 (4e-05) | 1e-07 (2e-07) | never (116) | never (never) | 8 / 8 of 8 |
| handle-press-v3 | random | 3e-08 (1e-06) | 5e-07 (4e-05) | 1e-06 (1e-04) | 1e-06 (1e-04) | 7e-06 (3e-04) | never (never) | never (never) | 0 / 0 of 8 |
| handle-pull-side-v3 | expert | 1e-08 (4e-08) | 2e-08 (4e-08) | 7e-07 (2e-06) | 1e-06 (2e-06) | 3e-06 (1e-05) | never (never) | never (never) | 8 / 8 of 8 |
| handle-pull-side-v3 | random | 1e-08 (4e-08) | 2e-08 (4e-08) | 1e-08 (4e-08) | 1e-08 (4e-08) | 5e-07 (1e-06) | never (never) | never (never) | 0 / 0 of 8 |
| handle-pull-v3 | expert | 1e-08 (4e-08) | 3e-08 (4e-08) | 6e-07 (3e-06) | 2e-06 (5e-06) | 2e-06 (7e-06) | never (never) | never (never) | 8 / 8 of 8 |
| handle-pull-v3 | random | 1e-08 (4e-08) | 3e-08 (4e-08) | 2e-08 (4e-08) | 1e-08 (4e-08) | 5e-07 (3e-06) | never (never) | never (never) | 0 / 0 of 8 |
| lever-pull-v3 | expert | 9e-08 (1e-07) | 6e-08 (7e-08) | 1e-06 (4e-06) | 4e-07 (4e-06) | 5e-05 (5e-04) | never (224) | never (350) | 8 / 8 of 8 |
| lever-pull-v3 | random | 9e-08 (1e-07) | 6e-08 (7e-08) | 9e-08 (1e-07) | 3e-08 (3e-08) | 1e-07 (1e-07) | never (never) | never (never) | 0 / 0 of 8 |
| peg-insert-side-v3 | expert | 1e-08 (2e-08) | 6e-06 (6e-06) | 6e-06 (2e-05) | 7e-06 (3e-05) | 5e-05 (1e-04) | never (159) | never (never) | 8 / 8 of 8 |
| peg-insert-side-v3 | random | 1e-08 (2e-08) | 6e-06 (6e-06) | 6e-06 (6e-06) | 6e-06 (6e-06) | 6e-06 (6e-05) | never (never) | never (never) | 0 / 0 of 8 |
| peg-unplug-side-v3 | expert | 7e-08 (7e-06) | 9e-07 (2e-05) | 3e-04 (3e-03) | 1e-03 (9e-02) | 1e-03 (8e-02) | never (61) | never (91) | 8 / 8 of 8 |
| peg-unplug-side-v3 | random | 7e-08 (7e-06) | 9e-07 (2e-05) | 2e-05 (5e-05) | 4e-05 (5e-05) | 1e-04 (1e-03) | never (never) | never (never) | 0 / 0 of 8 |
| pick-out-of-hole-v3 | expert | 1e-04 (1e-04) | 1e-06 (1e-06) | 5e-08 (5e-08) | 2e-05 (4e-05) | 4e-05 (1e-04) | never (never) | never (never) | 8 / 8 of 8 |
| pick-out-of-hole-v3 | random | 1e-04 (1e-04) | 1e-06 (1e-06) | 5e-08 (5e-08) | 7e-08 (7e-08) | 6e-08 (6e-08) | never (never) | never (never) | 0 / 0 of 8 |
| pick-place-v3 | expert | 1e-05 (5e-04) | 5e-05 (7e-05) | 6e-05 (1e-04) | 6e-05 (1e-04) | 6e-05 (1e-04) | never (never) | never (never) | 8 / 8 of 8 |
| pick-place-v3 | random | 1e-05 (5e-04) | 5e-05 (7e-05) | 4e-05 (8e-05) | 6e-05 (9e-05) | 6e-05 (1e-01) | never (143) | never (never) | 0 / 0 of 8 |
| pick-place-wall-v3 | expert | 3e-05 (4e-05) | 5e-05 (5e-05) | 6e-05 (2e-04) | 6e-05 (2e-04) | 7e-05 (5e-04) | never (never) | never (never) | 8 / 8 of 8 |
| pick-place-wall-v3 | random | 3e-05 (4e-05) | 5e-05 (6e-05) | 6e-05 (7e-05) | 5e-05 (8e-05) | 6e-05 (2e+00) | never (177) | never (259) | 0 / 0 of 8 |
| plate-slide-back-side-v3 | expert | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-07 (2e-07) | 3e-07 (4e-07) | 2e-07 (2e-07) | never (never) | never (never) | 8 / 8 of 8 |
| plate-slide-back-side-v3 | random | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-07) | never (never) | never (never) | 0 / 0 of 8 |
| plate-slide-back-v3 | expert | 3e-10 (3e-10) | 3e-10 (3e-10) | 2e-07 (2e-07) | 5e-07 (6e-07) | 8e-07 (8e-07) | never (never) | never (never) | 8 / 8 of 8 |
| plate-slide-back-v3 | random | 3e-10 (3e-10) | 3e-10 (3e-10) | 3e-10 (3e-10) | 3e-10 (3e-10) | 3e-10 (7e-07) | never (never) | never (never) | 0 / 0 of 8 |
| plate-slide-side-v3 | expert | 2e-08 (2e-08) | 2e-08 (2e-08) | 1e-06 (1e-06) | 1e-06 (1e-06) | 7e-07 (1e-06) | never (never) | never (never) | 8 / 8 of 8 |
| plate-slide-side-v3 | random | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (7e-07) | never (never) | never (never) | 0 / 0 of 8 |
| plate-slide-v3 | expert | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-07 (5e-07) | 4e-07 (6e-07) | 4e-07 (6e-07) | never (never) | never (never) | 8 / 8 of 8 |
| plate-slide-v3 | random | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (7e-07) | never (never) | never (never) | 0 / 0 of 8 |
| push-back-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-06 (4e-06) | 7e-06 (3e-03) | never (355) | never (never) | 8 / 8 of 8 |
| push-back-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| push-v3 | expert | 7e-06 (2e-05) | 5e-05 (8e-05) | 1e-03 (4e-03) | 5e-04 (4e-03) | 5e-04 (4e-01) | never (134) | never (175) | 8 / 8 of 8 |
| push-v3 | random | 7e-06 (2e-05) | 5e-05 (8e-05) | 5e-05 (8e-05) | 5e-05 (7e-05) | 6e-05 (9e-01) | never (174) | never (193) | 0 / 0 of 8 |
| push-wall-v3 | expert | 1e-05 (2e-05) | 4e-05 (8e-05) | 1e-03 (9e-03) | 1e-03 (8e-03) | 1e-03 (8e-03) | never (43) | never (never) | 8 / 8 of 8 |
| push-wall-v3 | random | 1e-05 (2e-05) | 4e-05 (8e-05) | 6e-05 (7e-05) | 5e-05 (8e-05) | 6e-05 (5e-02) | never (180) | never (329) | 0 / 0 of 8 |
| reach-v3 | expert | 1e-05 (5e-04) | 5e-05 (7e-05) | 4e-05 (8e-05) | 5e-05 (7e-05) | 5e-05 (6e-05) | never (never) | never (never) | 8 / 8 of 8 |
| reach-v3 | random | 1e-05 (5e-04) | 5e-05 (7e-05) | 4e-05 (8e-05) | 6e-05 (9e-05) | 5e-05 (4e-01) | never (143) | never (217) | 0 / 0 of 8 |
| reach-wall-v3 | expert | 9e-06 (6e-04) | 4e-05 (6e-05) | 4e-05 (6e-05) | 3e-05 (6e-05) | 2e-05 (4e-05) | never (never) | never (never) | 8 / 8 of 8 |
| reach-wall-v3 | random | 5e-06 (6e-04) | 4e-05 (6e-05) | 4e-05 (5e-05) | 3e-05 (6e-05) | 3e-05 (4e-02) | never (308) | never (386) | 0 / 0 of 8 |
| shelf-place-v3 | expert | 1e-08 (3e-08) | 5e-08 (5e-08) | 1e-06 (7e-06) | 7e-06 (5e-03) | 6e-05 (5e-03) | never (69) | never (82) | 7 / 7 of 8 |
| shelf-place-v3 | random | 1e-08 (3e-08) | 5e-08 (5e-08) | 5e-08 (5e-08) | 5e-08 (2e-07) | 5e-08 (4e-03) | never (271) | never (never) | 0 / 0 of 8 |
| soccer-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 3e-05 (1e-04) | 1e-04 (1e-02) | 8e-04 (2e+00) | never (109) | never (152) | 7 / 7 of 8 |
| soccer-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (4e-03) | never (never) | never (never) | 0 / 0 of 8 |
| stick-pull-v3 | expert | 1e-03 (1e-03) | 5e-05 (5e-05) | 2e-05 (1e-04) | 2e-04 (2e-03) | 2e-03 (1e-01) | never (88) | never (262) | 8 / 8 of 8 |
| stick-pull-v3 | random | 1e-03 (1e-03) | 5e-05 (5e-05) | 7e-07 (7e-07) | 7e-07 (7e-06) | 3e-06 (1e-02) | never (214) | never (never) | 0 / 0 of 8 |
| stick-push-v3 | expert | 1e-03 (1e-03) | 5e-05 (5e-05) | 9e-06 (3e-05) | 7e-05 (1e-04) | 6e-05 (2e-02) | never (456) | never (never) | 8 / 8 of 8 |
| stick-push-v3 | random | 1e-03 (1e-03) | 5e-05 (5e-05) | 7e-07 (7e-07) | 7e-07 (1e-05) | 3e-06 (6e-01) | never (181) | never (189) | 0 / 0 of 8 |
| sweep-into-v3 | expert | 2e-08 (3e-08) | 4e-08 (4e-08) | 1e-04 (1e-03) | 8e-05 (1e-02) | 9e-05 (1e-02) | never (49) | never (56) | 6 / 6 of 8 |
| sweep-into-v3 | random | 2e-08 (3e-08) | 4e-08 (4e-08) | 4e-08 (8e-08) | 4e-08 (8e-08) | 4e-08 (3e-03) | never (216) | never (never) | 0 / 0 of 8 |
| sweep-v3 | expert | 2e-08 (3e-08) | 2e-08 (8e-08) | 1e-06 (4e-06) | 3e-06 (1e-05) | 2e-06 (1e-05) | never (never) | never (never) | 8 / 8 of 8 |
| sweep-v3 | random | 2e-08 (3e-08) | 2e-08 (8e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| window-close-v3 | expert | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 4e-08 (2e-07) | never (never) | never (never) | 8 / 8 of 8 |
| window-close-v3 | random | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | never (never) | never (never) | 0 / 0 of 8 |
| window-open-v3 | expert | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | 2e-08 (5e-08) | never (never) | never (never) | 8 / 8 of 8 |
| window-open-v3 | random | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | never (never) | never (never) | 0 / 0 of 8 |

</details>

## Contact pairs and contact room

**Pairs.** `tools/contact_pairs.py`,
`docs/data/contact-pairs-gpu-9c522e7.jsonl`. Along Meta-World's expert (4
episodes a task, every 5th step: 400 states a task), each state's configuration
is given to C MuJoCo (Meta-World's model) and to MuJoCo Warp (through
metaworld-mjx), and the contacts are compared geom pair by geom pair. 489 pairs
touch on either side (502 on 3.10). Across them (pair-states):

| | `973aff4` (3.10) | `9c522e7` (4.1) |
|---|---:|---:|
| Pair-states touching in C / in Warp | 76,234 / 74,884 | 82,247 / 78,482 |
| Touching in C only | 1,370 | 3,777 |
| Touching in Warp only | 20 | 12 |
| Largest gap in the deepest point's depth, m | 8.7e-7 | 5.2e-2 (3.5e-4 without the two pairs below) |

Of the 3,777 states where only C has a contact, 2,161 are the button and its box
in the four button-press tasks (button-press-topdown-v3 511,
button-press-topdown-wall-v3 523, button-press-v3 528, button-press-wall-v3 599:
box geoms 41 and 42 against the button's cylinder, Warp 0); on 3.10 the three
tasks without a wall had 1,302 such states and button-press-wall-v3 had 1.
differences.md records C 4.1's button rubbing its housing at float64 rounding
overlaps, which float32 cannot follow; that explanation was not re-checked here.
Those tasks' returns are equivalent (button-press-v3 -0.7%, button-press-wall-v3
+1.8%, button-press-topdown-v3 +0.1%, button-press-topdown-wall-v3 -0.7%; 3.10:
-0.4%, -0.8%, +0.7%, -0.1%) and their successes (Meta-World / port of 256) are
button-press-v3 256/256, button-press-wall-v3 250/246, button-press-topdown-v3
256/256, button-press-topdown-wall-v3 256/256. 1,600 are the plate-slide tasks'
puck on the table (all 400 states in each of the four tasks): C 4.1 keeps the
puck's four table contacts at distance 0 with no force, and the port excludes
the pair on purpose (differences.md). The remaining 16: basketball-v3 4,
coffee-pull-v3 2, peg-unplug-side-v3 4, pick-out-of-hole-v3 4,
pick-place-wall-v3 1, push-v3 1. Warp-only (12): assembly-v3 1,
peg-unplug-side-v3 3, stick-pull-v3 4, stick-push-v3 4. The two deepest gaps are
on button-press-wall-v3, the left claw and the left pad against the button's
geom 47 (4.9e-2 and 5.2e-2 m), touching on both sides in 332 and 318 of 400
states; their mean contact normals are 90.0 degrees apart. The claw's pair was
the 3.10 outlier too (89.8 degrees, 27 states). The cause is not found. Without
them the largest depth gap is 3.5e-4 m (box-close-v3, top_link/geom42) and the
largest normal angles are 7.5, 5.1 and 3.3 degrees (coffee-pull-v3,
door-unlock-v3, door-close-v3). On 7 of the 489 pairs the mean point count
differs by more than 0.1 (3.10: 45 of 502); the largest is peg-unplug-side-v3's
plug/geom41 and plug_wall/geom48: 2.5 in C, 1.8 in Warp.

**Room.** `tools/warp_room.py`, `docs/data/warp-room-gpu-9c522e7.jsonl`. MuJoCo
Warp gives all environments stepped at once one buffer of `naconmax` contact
slots, and each environment `njmax` constraint rows; what does not fit is
dropped, so the port raises instead (d7b8877). 8 worlds, the expert for 500
steps, 50 tasks: the most contacts one world held is 53 (stick-pull-v3), then 52
(button-press-v3), 51 and 50 (3.10: 61, 52, 47, 45); the most constraint rows
215 (stick-pull-v3; 3.10: 228); the most in one batch of 8 409 (3.10: 443).
`VectorEnv` sizes 96 slots a lane, 1.5 times the most a world held when it was
measured (63 on the CPU).

## Stage by stage

`tools/stage_diff.py`. From the same MuJoCo state, each side runs one physics
step in stages (kinematics, collision, constraint, velocity, acceleration,
solver, integration) and each stage's outputs are compared; a stage "departs"
when a quantity is beyond a tolerance set from float32 rounding (perturbation
9.5e-7, relative 1e-5, contact normals 1e-4). "Isolated" runs each of Warp's
stages from C's inputs, so a departure belongs to that stage. "Chained" runs
Warp's own pipeline, so earlier departures carry forward. A state counts once
per stage. A third comparison, same-model, gave the chained counts again. The
sweeps: 50 tasks, 300 states each, CPU (`stage-diff-cpu-0937cce.jsonl`, before
the weld patch; `stage-diff-cpu-0603b81.jsonl`, with it; both on 3.10), and 11
tasks with past gaps, 300 states each, on the GPU at `973aff4` on 3.10
(`stage-diff-gpu-973aff4.jsonl`) and at `9c522e7` on 4.1
(`stage-diff-gpu-9c522e7.jsonl`, with the two patches that remain on 4.1).

| Stage, states departing | CPU 50 tasks, `0937cce` (15,000 states), isolated | CPU 50 tasks, `0603b81`, isolated | GPU 11 tasks, `973aff4` (3.10; 3,300 states), isolated | GPU 11 tasks, `973aff4`, chained | GPU 11 tasks, `9c522e7` (4.1; 3,300 states), isolated | GPU 11 tasks, `9c522e7`, chained |
|---|---:|---:|---:|---:|---:|---:|
| Kinematics | 600 | 600 | 0 | 0 | 0 | 0 |
| Collision | 3,845 | 3,845 | 648 | 639 | 143 | 150 |
| Constraint | 10,607 | 10,607 | 2,125 | 2,352 | 2,117 | 2,189 |
| Velocity (the weld rows' reference acceleration) | 4,308 | 17 | 2 | 661 | 1 | 341 |
| Acceleration | 0 | 0 | 0 | 13 | 0 | 22 |
| Solver | 3 | 3 | 1 | 202 | 1 | 25 |
| Integration | 1 | 1 | 0 | 513 | 6 | 195 |

- **Weld.** On 3.10, before the patch, Warp's weld rows (the hand's mocap
  constraint) departed from C's in 4,308 of 15,000 states, all 50 tasks; after
  it, 17 (hammer-v3 2 and soccer-v3 1 on a weld row's `efc.aref`, the largest
  gap 5.8e-4; stick-pull-v3 14 on a contact row's velocity). Chained, the solver
  stage departed in 2,130 states before and 1,097 after. On 4.1 the patch is
  deleted (Warp 4.1 gives C's weld rows): the velocity stage departs in 1
  isolated (hammer-v3, an equality row's `efc.aref`), 341 chained (3.10: 661).
- **Kinematics, 600 states**: basketball-v3 and sweep-v3 (all 300 states of
  each), the goal site's `site_xpos`. These goal sites are compiled in their
  body's frame, and a2355fd keeps the compiled offset at reset as C does. The
  CPU sweeps ran before that commit; the GPU run did not include these tasks.
- **Constraint, `efc.pos`**: 2,117 of the GPU's 3,300 states on 4.1 (2,125 on
  3.10), and most of the CPU's 10,607, depart on `efc.pos` of friction rows. The
  lead's notes from the CPU sweep attribute this to bookkeeping (Warp writes the
  1 mm gripper margin into the row's position where C writes 0; `efc.aref` and
  `efc.D` agree). On the 4.1 rows the worst `efc.pos` gap of every task with a
  departure is 1.0e-3, the size of that margin, which fits the note; the rows
  were not otherwise checked, and the departure hides later stages in the
  chained mode. **Not resolved here.**
- **Collision** on the GPU: 143 states on 4.1 (648 on 3.10), by quantity contact
  count (44; 3.10 409), normal (25; 171) and position (74; 68); per-quantity
  counts are lower bounds. Contact by contact, see the pairs section. Chained,
  the integration stage departs in 195 states (513 on 3.10) and the solver in 25
  (202).

## Model diff

`tools/model_diff.py`, `docs/data/model-diff-9c522e7.jsonl`. For each of the 50
tasks, Meta-World's compiled model against the port's, field by field, loaded
and after 3 resets (episode-start and derived values), 350 comparisons. **One
undocumented difference, on two tasks** (push-v3, push-wall-v3, in all 6 of
their comparisons after a reset): the goal site's `site_pos` is 5.7e-6 m off
(0.019968 m against 0.019973 m in height), over the 1e-6 bound (on 3.10 it was
within it). The port's C calibration of the puck's resting height ran with
native CCD off; fixed in 93593db (see "The 5 failures" above).
Every other differing field is documented:

- `opt.iterations`, `opt.ls_iterations`: 6 and 6 against 50 and 50 on the
  default solver setting (`SawyerXYZConfig(solver_iterations=50,
  ls_iterations=50)` is Meta-World's);
- `opt.disableflags`: the port sets native CCD off (and, on 3.10, islands off;
  see differences.md); `opt.warn_overflow`: the port prints nothing at the
  solver's iteration limit;
- `body_pos` after reset (33 tasks): bodies the reset places; compared by the
  reset gap, below;
- `site_pos` on 6 tasks (basketball-v3, door-lock-v3, door-unlock-v3,
  faucet-close-v3, faucet-open-v3, sweep-v3): the goal markers and same-frame
  sites that nothing reads (differences.md, "Rendering only");
- the excluded flush contact pair, the plate-slide puck and the table, on the 4
  plate-slide tasks (the pair tables and the names they shift;
  differences.md).

707 fields were compared (676 on 3.10; the exclusion adds fields); the rest
match, geom margins included. The largest reset gap of a model field is 5.7e-6
(the push goal site above); the largest elsewhere is 4.8e-8.

## Task code, traced

`tools/task_trace.py`, `docs/data/task-trace-f849761.jsonl` (C MuJoCo 4.1,
at `f849761`) and `task-trace-4f1ffd2.jsonl` (C 3.10, at `4f1ffd2`). The physics is
the input boundary: C MuJoCo computes each state's kinematics, contacts and
constraint forces, and both sides' task code (Meta-World's `evaluate_state`
and observation, the port's `_get_obs` and `compute_reward`, in float64) reads
the same arrays. From each of Meta-World's expert states, segments in joint
space are sampled; every jump of a flag (success, near_object, grasp_success)
or of the reward is located by bisection on each side and the two locations
compared, and both sides are compared 3 micrometres either side of each edge.
At `f849761`, on 4.1: 50 tasks, 219,150 states, 12,791 jumps on Meta-World's
side, **0 unmatched** on the port's, none dropped (largest bracket count
11,032, cap 16,384). Largest gaps over the tasks: observation 3.0e-8
(door-close-v3), reward 1.5e-6 (dial-turn-v3), success 0; the tool recorded 0
disagreements. `grasp_success` differs on 14 tasks, as on 3.10: the port does
not reproduce that diagnostic (differences.md), so the tool counts it and
leaves it out of the disagreements. Reset draws (2,000 a task): the port's
bounds are Meta-World's to 1.2e-7, the smallest Kolmogorov-Smirnov p over the
tasks is 0.013 (assembly-v3), and none of the 10,000 port draws tested is one
Meta-World's rejection loop would redraw. At 16 reset vectors a task the first
observation agrees to a median of 2.5e-7; the largest gaps are disassemble-v3
(7.7e-3) and door-lock-v3 (2.5e-4), then 1.3e-4 or less.

At `4f1ffd2`, on 3.10, the same check gave 219,517 states, 12,920 jumps,
0 unmatched, observation 3.0e-8, reward 1.8e-6 and the same reset figures.
(Before 5664c1d, 29 of 100,000 sweep-into-v3 draws were refused by
Meta-World.)

At `9c522e7` the test that holds the port's reset draws to Meta-World's
(`tests/test_task_trace.py`) fails on one value: peg-insert-side-v3's
`peg_head_pos_init` is 1.01e-5 off, against a bound of 1e-5: C 4.1 slides the
peg 1.01e-5 m in x as it lands during the hand settle, where C 3.10 and the port
slide it 8e-9 m (see "The 5 failures" above). Fixed by calibrating the
head with C at construction.

What this does not cover: a comparison that occurs on one side only. On 15
tasks one side has a comparison, with a line the other never reaches in the
probed states (for example `reward.py:64` on door-close-v3, which Meta-World's
expert states never trigger). "Not detected" means no jump differs where
both sides cross; it does not prove those lines identical. Constants such as
`hand_init_pos` and the mocap bounds are covered only through reset bounds
and the goal space.

## Resets

On 4.1: the one-step reset row (above), the reset draws of the task trace
(above), the 64-draw gap survey and the reset sequence (both below, at
`f849761`). The door reset ran on C 3.10 and was not repeated.

**64 resets per task, on 4.1.** `docs/data/reset-gaps-f849761.jsonl` (GPU,
`f849761`, 50 tasks, 64 draws, seed 0): the port's start against Meta-World's
on C 4.1, given the same reset vector, over the first observation, the hand
and every joint (arm included). The median over tasks of each task's largest
gap is 2.3e-7 in the first observation, 4.5e-6 in joint positions and 1.9e-5
in joint velocities. The tasks that stand out are the ones where a reset
knocks something: disassemble-v3 (4.2e-2 in the nut's position, 10 draws of 64
over 1e-3), box-close-v3 (3.4e-3, 2 draws), and peg-unplug-side-v3's plug
velocity (9.7 rad/s at most, 34 draws over 1e-3). Elsewhere joint positions
are within 1.8e-4 and joint velocities within 1.4e-2 (handle-press and
handle-pull; 5.1e-3 on the three coffee tasks, where every draw is over 1e-3).
The hand is within 4.9e-5 on every task. Before the weld fix, on 3.10, the arm
was 4.2e-3 rad and 3.9e-2 rad/s off (below).

**One reset, first observation.** The "Reset" row of the one-step table above:
given Meta-World's reset vector, the first observation agrees to a median (over
tasks) of 1.9e-7 on the GPU at `9c522e7` (2.0e-7 on 3.10 at `973aff4`), except
disassemble-v3 (6.7e-3; 0.56 on 3.10, below). Over 64 draws
(`docs/data/reset-gaps-efdd3d9-0e87353.jsonl`, CPU, before the weld fix), the
largest gaps per task were 2.2e-4 for 41 tasks (the hand's settle, closed by the
weld fix), handle-press-v3 and handle-pull-v3 6.8e-4, door-lock-v3 5.8e-4,
door-unlock-v3 3.8e-4, box-close-v3 4.5e-3, disassemble-v3 0.92. The earlier
claim that the first observation is within 1.8e-3 does not hold over 64 draws.

**Reset sequence.** `tools/reset_sequence.py` runs Meta-World's reset (a
`reset_model`, `mj_resetData`, then a second `reset_model`) against a single
`reset_model`, in C, 50 tasks, 64 draws, seed 0.

On 4.1 (`docs/data/reset-sequence-f849761.jsonl`) the split is the one 3.10
gave, task for task: 35 tasks bitwise identical either way, the same 9 tasks
differing in the start (largest gaps: peg-unplug-side's plug velocity 28.8,
disassemble 1.68 and box-close 0.18 in position, door-lock 1.07 and
door-unlock 0.75 in velocity), and the same 6 whose largest gap is in the
first observation (0.05 to 0.20). The port's sequence (Meta-World's reset with
the first call's hand settle skipped) is bitwise identical to Meta-World's
own reset on all 50 tasks.

On 3.10: 35 tasks are bitwise
identical either way; 9 differ in the start (box-close, disassemble,
door-lock, door-unlock, handle-press, handle-pull, handle-press-side,
handle-pull-side, peg-unplug-side); 6 differ only in the first observation's
object position (dial-turn, drawer-open, faucet-open, lever-pull,
window-close, window-open), within 2.2e-4 of the port. The port settles every
task as the second call does (`160c228`, with `7389da3`, `48e34a8`, `1450358`,
`f5aadae`, `882688d` for the individual tasks). The two reset-gap files
(`efdd3d9`, double reset on the 9 tasks; `0e87353`, on all 50) are bitwise
identical per task, as the C survey predicts for the 41 tasks that gain the
second settle.

Where something is knocked, float32 Warp knocks it differently: disassemble-v3's
nut (the peg knocks it in 38% of resets, measured when 7389da3 was made) up
to 0.9 off in its quaternion, box-close-v3's lid up to
4.5e-3, peg-unplug-side-v3's plug spin by a median 0.01 rad/s (one draw in
64 by 9 to 50 rad/s). On disassemble-v3 the expert's success was 128 of 128
before the second reset and 120 of 128 after (Meta-World 124 of 128), return
standard deviation 445 to 1,013 (Meta-World 894), at 128 episodes. At 256
episodes (`default` solver), 239 of 256 against Meta-World's 241 on 3.10 at
`973aff4`; 241 of 256 against 241 on 4.1 at `9c522e7` (paired: 1 gained, 1 lost).
The nut and the lid figures above are from 3.10.

**Left open**: the arm is not settled at reset on every task (Meta-World's wrist
moves up to 1.7 rad/s; before the weld fix the port's joints were 4.2e-3 rad
and 3.9e-2 rad/s off, the hand within 1.5e-4; on 4.1 the port follows that
motion to within the gaps above); `qacc_warmstart`, `ctrl`
and `act` are kept by the port's second reset where `mj_resetData` zeroes
them.

**Door reset.** `docs/data/door-reset-dea1568-f5aadae.jsonl`: door-lock and
door-unlock settle the hand with the door placed; the first observation's gap
fell from 7.6e-3 to 1.3e-3 and `init_tcp`'s from 1.0e-2 to 1.4e-3 (16 draws).

## Islands

`tools/islands.py`, `docs/data/islands-f849761.jsonl`. Warp solves the whole
scene at once rather than per island (`mjDSBL_ISLAND`). Meta-World's expert in
C MuJoCo 4.1, with and without the flag, 50 tasks, 64 episodes a task, at
`f849761`: successes are equal on every task, and the median episode length
differs on one task (disassemble-v3, 98.5 against 99.5 steps). Mean return moves
by 1% or more on 3 tasks: coffee-push-v3 -2.1%, box-close-v3 +1.8%,
peg-unplug-side-v3 +1.3%; it moves by under 0.1% on the other 47. 1,244 of the
3,200 episodes are bit-identical, and all 64 are on 8 tasks: island splitting
changes the order of the solver's sums, and a contact-rich episode then
diverges, as between two MuJoCo releases (below), without moving the
outcome. Each side is one run on the same reset vectors; the return
shifts were not tested against the episode spread.

On push-v3 alone, on a CPU Mac at `a2355fd` on C 3.10
(`docs/data/islands-push-v3.jsonl`): mean return 4434.2 on both, 64 of 64
successes on both, median 59.5 steps on both, 62 of 64 episodes bit-identical.

## Meta-World's own spread between MuJoCo releases

Meta-World 3.1.2 pins MuJoCo 3.3.0 on Python below 3.14 and allows any 3.x on
3.14. We now check against it on 4.1, the release the port's engine is (3.10
until `973aff4`). How far does Meta-World's own expert move between releases?
First 3.3.0 against 3.10:
`tools/mujoco_versions.py compare`, `docs/data/metaworld-mujoco330-c6c4414.jsonl`
against `metaworld-mujoco310-c6c4414.jsonl`, bob CPU, 256 episodes, seed 0,
the same goals episode for episode.

- Returns move by 10% or more on 10 tasks: hammer-v3 +34.8%, coffee-push-v3
  -34.0%, stick-pull-v3 -32.9%, stick-push-v3 -32.1% (median steps to success
  75 to 33), plate-slide-side-v3 +29.8%, button-press-wall-v3 -24.3%,
  sweep-into-v3 -18.4%, pick-out-of-hole-v3 +13.6%, button-press-v3 -10.1%,
  push-v3 +10.1%; door-unlock-v3 +6.6%.
- Steps to success: door-lock-v3 66 to 117.5, peg-unplug-side-v3 105.5 to 93,
  stick-push-v3 75 to 33.
- Success: shelf-place-v3 248 to 256 of 256 (interval +0.014 to +0.055,
  excludes 0); the others agree within their intervals.
- Before the Warp fixes, the port sat nearer 3.3.0 than 3.10 on some of these
  (coffee-push-v3 3186, stick-push-v3 1102, button-press-wall-v3 4214,
  hammer-v3 2385): Warp's single box-cylinder contact resembles C 3.3.0's.

Then 3.10 against 4.1, the move this recheck made: the Meta-World side of
`same-policy-gpu-973aff4.jsonl` against that of `same-policy-gpu-9c522e7.jsonl`
(256 episodes, seed 0, the same goals, default rows).

- Returns move by 10% or more on 6 tasks: stick-pull-v3 +27.2%, hammer-v3
  -26.9%, coffee-push-v3 +26.7%, door-unlock-v3 +21.5%, button-press-wall-v3
  +17.3%, button-press-v3 -13.2%; by 5 to 10% on 5 more: handle-press-side-v3
  -8.0%, plate-slide-side-v3 +7.1%, box-close-v3 -6.4%, sweep-into-v3 -5.4%,
  stick-push-v3 +5.1%. The port moved the same way on all 6 of the first group
  (stick-pull-v3 +34.5%, hammer-v3 -26.5%, coffee-push-v3 +37.8%, door-unlock-v3
  +18.8%, button-press-wall-v3 +20.4%, button-press-v3 -13.5%).
- Success moves by 5 episodes of 256 or more on 5 tasks: hand-insert-v3 256 to
  244, shelf-place-v3 256 to 228, box-close-v3 225 to 248, peg-insert-side-v3
  252 to 247, peg-unplug-side-v3 253 to 248.
- Median steps to success move by 5 or more on 4 tasks: coffee-pull-v3 86 to 80,
  disassemble-v3 116 to 98, bin-picking-v3 118 to 123, box-close-v3 107 to 120.

Last, 3.3.0 against 4.1 directly, the move between the release Meta-World pins
and the release this port checks against: `tools/mujoco_versions.py compare`,
`metaworld-mujoco330-c6c4414.jsonl` against the Meta-World side of the default
rows of `same-policy-gpu-9c522e7.jsonl` (256 episodes, seed 0, the same goals
episode for episode).

- Returns move by 10% or more on 9 tasks: plate-slide-side-v3 +39.0%,
  door-unlock-v3 +29.5%, stick-push-v3 -28.6%, sweep-into-v3 -22.9%,
  button-press-v3 -22.0%, coffee-push-v3 -16.3%, pick-out-of-hole-v3 +14.6%,
  stick-pull-v3 -14.6%, button-press-wall-v3 -11.3%; by 5 to 10% on 3 more:
  handle-press-side-v3 -8.3%, push-v3 +6.4%, button-press-topdown-v3 -5.3%.
  hammer-v3, +34.8% from 3.3.0 to 3.10, is back within 1.4% of 3.3.0 on 4.1.
- Success intervals exclude 0 on 5 tasks: shelf-place-v3 248 to 228 of 256,
  box-close-v3 232 to 248, hand-insert-v3 254 to 244, peg-insert-side-v3 255
  to 247, push-back-v3 250 to 255.
- Median steps to success move by 5 or more on 6 tasks: door-lock-v3 66 to
  117, stick-push-v3 75 to 33, disassemble-v3 116.5 to 98, peg-unplug-side-v3
  105.5 to 90.5, box-close-v3 107 to 120, bin-picking-v3 115 to 123.

So on these tasks "Meta-World's return" depends on its MuJoCo release by tens
of percent. We use 4.1 because it is the port's engine release and the one
on which the port can be identical up to float32. When you compare with
Meta-World, state your MuJoCo version.

<details>
<summary>Per task</summary>

| Task | Success of 256, 3.3.0 → 3.10 | Difference, 90% CI (points as fraction) | Steps to success (median) | Return, 3.3.0 → 3.10 |
|---|---|---|---|---|
| assembly-v3 | 256 → 256 | -0.010 to +0.010 | 89.0 → 89.0 | 4310 → 4310 (-0.0%) |
| basketball-v3 | 250 → 248 | -0.034 to +0.017 | 92.0 → 91.0 | 4099 → 4083 (-0.4%) |
| bin-picking-v3 | 256 → 256 | -0.010 to +0.010 | 115.0 → 118.0 | 3922 → 3933 (+0.3%) |
| box-close-v3 | 232 → 225 | -0.073 to +0.018 | 107.0 → 107.0 | 2774 → 2862 (+3.2%) |
| button-press-topdown-v3 | 256 → 256 | -0.010 to +0.010 | 66.0 → 66.0 | 3789 → 3661 (-3.4%) |
| button-press-topdown-wall-v3 | 256 → 256 | -0.010 to +0.010 | 57.0 → 57.0 | 2111 → 2128 (+0.8%) |
| button-press-v3 | 256 → 256 | -0.010 to +0.010 | 60.0 → 60.0 | 563 → 507 (-10.1%) |
| button-press-wall-v3 | 250 → 250 | -0.024 to +0.024 | 64.0 → 64.0 | 4153 → 3142 (-24.3%) |
| coffee-button-v3 | 256 → 256 | -0.010 to +0.010 | 36.0 → 36.0 | 505 → 505 (+0.0%) |
| coffee-pull-v3 | 256 → 256 | -0.010 to +0.010 | 80.0 → 86.0 | 4263 → 4209 (-1.3%) |
| coffee-push-v3 | 256 → 256 | -0.010 to +0.010 | 55.0 → 57.0 | 2960 → 1955 (-34.0%) |
| dial-turn-v3 | 256 → 256 | -0.010 to +0.010 | 72.0 → 72.0 | 4080 → 4092 (+0.3%) |
| disassemble-v3 | 238 → 241 | -0.025 to +0.049 | 116.5 → 116.0 | 3614 → 3631 (+0.5%) |
| door-close-v3 | 256 → 256 | -0.010 to +0.010 | 69.0 → 69.0 | 4454 → 4454 (+0.0%) |
| door-lock-v3 | 256 → 256 | -0.010 to +0.010 | 66.0 → 117.5 | 3448 → 3458 (+0.3%) |
| door-open-v3 | 249 → 249 | -0.026 to +0.026 | 79.0 → 80.0 | 4405 → 4402 (-0.1%) |
| door-unlock-v3 | 256 → 256 | -0.010 to +0.010 | 43.0 → 43.0 | 3400 → 3624 (+6.6%) |
| drawer-close-v3 | 256 → 256 | -0.010 to +0.010 | 78.0 → 79.0 | 4249 → 4247 (-0.1%) |
| drawer-open-v3 | 256 → 256 | -0.010 to +0.010 | 88.0 → 88.0 | 4038 → 4038 (+0.0%) |
| faucet-close-v3 | 256 → 256 | -0.010 to +0.010 | 65.0 → 65.0 | 3818 → 3772 (-1.2%) |
| faucet-open-v3 | 256 → 256 | -0.010 to +0.010 | 59.0 → 59.0 | 4129 → 4137 (+0.2%) |
| hammer-v3 | 256 → 256 | -0.010 to +0.010 | 65.0 → 65.0 | 2712 → 3656 (+34.8%) |
| hand-insert-v3 | 254 → 256 | -0.004 to +0.023 | 58.0 → 58.0 | 4447 → 4331 (-2.6%) |
| handle-press-side-v3 | 256 → 256 | -0.010 to +0.010 | 43.0 → 43.0 | 1125 → 1122 (-0.3%) |
| handle-press-v3 | 256 → 256 | -0.010 to +0.010 | 32.0 → 29.5 | 1306 → 1280 (-2.0%) |
| handle-pull-side-v3 | 256 → 256 | -0.010 to +0.010 | 77.0 → 78.0 | 3083 → 3047 (-1.1%) |
| handle-pull-v3 | 256 → 256 | -0.010 to +0.010 | 104.0 → 104.0 | 3994 → 3994 (+0.0%) |
| lever-pull-v3 | 256 → 256 | -0.010 to +0.010 | 80.0 → 80.0 | 806 → 814 (+1.1%) |
| peg-insert-side-v3 | 255 → 252 | -0.031 to +0.004 | 75.0 → 74.0 | 4319 → 4264 (-1.3%) |
| peg-unplug-side-v3 | 252 → 253 | -0.015 to +0.024 | 105.5 → 93.0 | 1164 → 1173 (+0.8%) |
| pick-out-of-hole-v3 | 256 → 256 | -0.010 to +0.010 | 115.0 → 115.0 | 3429 → 3895 (+13.6%) |
| pick-place-v3 | 256 → 256 | -0.010 to +0.010 | 53.0 → 53.0 | 4393 → 4537 (+3.3%) |
| pick-place-wall-v3 | 255 → 255 | -0.014 to +0.014 | 85.0 → 86.0 | 4047 → 4197 (+3.7%) |
| plate-slide-back-side-v3 | 256 → 256 | -0.010 to +0.010 | 45.5 → 45.5 | 1161 → 1176 (+1.3%) |
| plate-slide-back-v3 | 256 → 256 | -0.010 to +0.010 | 54.5 → 54.5 | 1178 → 1147 (-2.6%) |
| plate-slide-side-v3 | 256 → 256 | -0.010 to +0.010 | 48.0 → 48.0 | 2915 → 3783 (+29.8%) |
| plate-slide-v3 | 256 → 256 | -0.010 to +0.010 | 51.0 → 51.0 | 4542 → 4594 (+1.2%) |
| push-back-v3 | 250 → 253 | -0.009 to +0.034 | 89.0 → 89.0 | 468 → 476 (+1.9%) |
| push-v3 | 256 → 256 | -0.010 to +0.010 | 60.0 → 60.5 | 3989 → 4391 (+10.1%) |
| push-wall-v3 | 256 → 256 | -0.010 to +0.010 | 80.0 → 80.0 | 4321 → 4462 (+3.3%) |
| reach-v3 | 256 → 256 | -0.010 to +0.010 | 47.0 → 47.0 | 4839 → 4839 (-0.0%) |
| reach-wall-v3 | 256 → 256 | -0.010 to +0.010 | 46.0 → 47.0 | 4802 → 4802 (-0.0%) |
| shelf-place-v3 | 248 → 256 | +0.014 to +0.055 | 91.0 → 90.5 | 2492 → 2584 (+3.7%) |
| soccer-v3 | 228 → 228 | -0.046 to +0.046 | 73.5 → 74.5 | 2851 → 2846 (-0.2%) |
| stick-pull-v3 | 232 → 238 | -0.017 to +0.064 | 112.0 → 108.0 | 878 → 589 (-32.9%) |
| stick-push-v3 | 256 → 256 | -0.010 to +0.010 | 75.0 → 33.0 | 1168 → 793 (-32.1%) |
| sweep-into-v3 | 231 → 231 | -0.044 to +0.044 | 54.0 → 55.0 | 2214 → 1806 (-18.4%) |
| sweep-v3 | 256 → 256 | -0.010 to +0.010 | 85.0 → 87.5 | 4370 → 4369 (-0.0%) |
| window-close-v3 | 256 → 256 | -0.010 to +0.010 | 80.0 → 80.0 | 3639 → 3568 (-2.0%) |
| window-open-v3 | 256 → 256 | -0.010 to +0.010 | 88.0 → 88.0 | 2161 → 2180 (+0.9%) |

</details>

## Episode by episode, and the float32 noise floor

The comparison above runs each side from its own reset draws, so each mean
return carries the spread between 256 reset vectors as well as any
difference between the simulators. Two tools remove that spread, both at
`9c522e7` on bob (3.10: `5fc93d8`), 256 episodes, `default` solver:

- `tools/same_policy.py --paired`
  (`docs/data/same-policy-paired-gpu-9c522e7.jsonl`): metaworld-mjx resets from
  Meta-World's own frozen reset vectors, episode for episode, and each episode's
  return is differenced with Meta-World's.
- `tools/fp_floor.py` (`docs/data/fp-floor-9c522e7.jsonl`): Meta-World against
  itself on C 4.1, on the same vectors, with its state after each reset (joint
  positions and velocities, the mocap pose) rounded to float32. This is the
  floor any float32 port starts from. It rounds only once per episode, so for
  chaotic tasks it is a lower bound of what float32 arithmetic at every step
  does.

| | metaworld-mjx against Meta-World, `5fc93d8` (3.10) | metaworld-mjx against Meta-World, `9c522e7` (4.1) | Meta-World float32 reset against Meta-World, 3.10 | Same, 4.1 |
|---|---:|---:|---:|---:|
| Success equivalent within ±5 points | 50 | 50 | 50 | 50 |
| Episodes whose success differs, all tasks (of 12,800) | 27 | 24 | 0 | 2 |
| Return equivalent within ±5% | 46 | 48 | 48 | 50 |
| Return, no difference found | 2 (coffee-push, sweep-into) | 2 (push-back, sweep-into) | 2 (coffee-push, stick-pull) | 0 |
| Return, different | 2 (push-back, stick-pull) | 0 | 0 | 0 |
| Episodes whose return is within 1% of Meta-World's, all tasks (of 12,800) | 11,273 | 11,585 | 12,446 | 12,361 |

On 4.1 the port is within ±5 points on success on all 50 tasks, and no task is
"different" on returns. The two "no difference found" are sweep-into-v3 (-5.4%
to +4.3%) and push-back-v3 (-6.9% to +1.4%). Paired, the unpaired verdicts
change: window-open-v3 is -0.01% to +0.00% (unpaired -2.9% (-5.6% to -0.3%)),
and stick-pull-v3, which was -13.6% to -0.6% on 3.10, is -0.5% to +2.4%. The
float32 floor is now 2 episodes whose success differs (3.10: 0) and "equivalent"
on returns on all 50 tasks.

The episodes whose success differs, by task: disassemble-v3 1 gained and 1 lost,
hand-insert-v3 1 gained and 0 lost, shelf-place-v3 0 gained and 4 lost,
box-close-v3 2 gained and 4 lost, soccer-v3 1 gained and 0 lost,
peg-unplug-side-v3 3 gained and 4 lost, stick-pull-v3 2 gained and 1 lost.
(3.10: disassemble-v3 6 gained and 10 lost, box-close-v3 4 and 2,
peg-unplug-side-v3 0 and 2, stick-pull-v3 1 and 1, basketball-v3 1 and 0.) The
floor's two: peg-unplug-side-v3 1 gained and 1 lost.

Most tasks are chaotic only in a few episodes: the median per-episode
return gap is below 1e-3 on 44 tasks (3.10: 38). Where it is not, the floor tells
chaos from a systematic difference:

| Task | Median per-episode return gap, port, 4.1 (3.10) | Episodes within 1% of Meta-World's return, port, 4.1 (3.10) | Same, float32 floor, 4.1 (3.10) |
|---|---:|---:|---:|
| button-press-wall-v3 | 5.7e-2 (3.6e-3) | 67 (237) | 173 (232) |
| stick-pull-v3 | 1.4e-2 (3.0e-2) | 105 (58) | 140 (141) |
| box-close-v3 | 1.2e-2 (1.0e-2) | 110 (120) | 252 (252) |
| peg-unplug-side-v3 | 3.1e-3 (4.2e-3) | 167 (166) | 212 (184) |
| sweep-into-v3 | 1.4e-3 (2.9e-5) | 162 (211) | 256 (256) |
| button-press-v3 | 1.3e-3 (3.7e-3) | 256 (227) | 256 (239) |
| coffee-push-v3 | 1.5e-4 (6.6e-3) | 181 (105) | 174 (184) |
| door-unlock-v3 | 8.3e-5 (4.8e-2) | 254 (29) | 256 (250) |
| disassemble-v3 | 3.0e-7 (2.9e-3) | 209 (169) | 255 (256) |

stick-pull, button-press-wall, coffee-push and peg-unplug-side are chaotic in
Meta-World itself: rounding the start to float32 already moves 116, 83, 82 and
44 of their 256 episodes by over 1%. On 3.10 door-unlock-v3 was the systematic
case (29 of 256 within 1%); on 4.1 it is 254 of 256, and its return interval is
-0.01% to +0.03%. Three tasks are well below their floor: box-close-v3 (110
against 252), sweep-into-v3 (162 against 256) and button-press-wall-v3 (67
against 173); stick-pull-v3 (105 against 140) and peg-unplug-side-v3 (167
against 212) are somewhat below. For the button tasks, see the contact pairs
above. **Open.**

## Run to run on a GPU

On 4.1, at `f849761`, on the CPU (`docs/data/repeat-cpu-f849761.jsonl`): reach-v3,
push-v3 and drawer-open-v3, 1 and 16 worlds, 500 steps, 3 repeats: every run
repeated bit for bit. The GPU rows on 4.1, with and without the opt-in
deterministic mode (`SawyerXYZConfig.deterministic`, differences.md):

- Default mode (`docs/data/repeat-gpu-default-f849761.jsonl`, two jobs, and
  `repeat-gpu-default-f677f73.jsonl`): with 1 world every run repeated bit for
  bit but one (a reach-v3 run first differed at step 499, by 5.6e-9; on 3.10
  1 world differed from step 394). With 16 worlds every run differed from
  step 1, in all 16 worlds by the end: joint gaps up to 3.4e-2 to 5.8e-2 on
  reach-v3 and push-v3, 1.2e-6 on drawer-open-v3.
- Deterministic mode (`docs/data/repeat-gpu-det-f677f73.jsonl`): reach-v3,
  push-v3 and drawer-open-v3 with 16 worlds repeated bit for bit over 500
  steps (gap 0, 3 repeats each). Each row records the model's determinism
  flags (7, every feature on). The deterministic rows measured at `f849761`
  are default-mode runs: `tools/repeat.py` passed the setting to the goal
  draws but not to the stepped environment, fixed at `f677f73`.

The rest of this section was measured at `4181be3` on MuJoCo 3.10.

`tools/repeat.py`, `docs/data/repeat-gpu-4181be3-{a,b,c}.jsonl`,
`repeat-cpu-4181be3-{a,b}.jsonl`. The same fixed keys and random actions,
3 repeats in one process, reach-v3, push-v3 and drawer-open-v3, 1 and 16
worlds, 500 steps. On the CPU every run repeated bit for bit. On the L40S
reach-v3 and push-v3 did not: with 1 world the joint positions first differ at
step 394 or 395 (gap 6e-4 to 1.3e-3 at the end); with 16 worlds from step 1
(gap 1e-2 to 7e-2 at the end). drawer-open-v3 differs too but barely (1 world
from step 455, 3e-7; 16 worlds from step 3, 2e-6). `--xla_gpu_deterministic_ops=true`
(run c) did not change reach-v3 or push-v3. A single GPU run
is therefore one draw of a chaotic contact system, not a number to the last
digit: this is part of why 256 episodes and intervals are used above.

## Speed

### On MuJoCo 4.1, at `c822522`

Timed on bob in windows the owner approved (labd plans
`2026-12-16-mwmjx-speed-41` and `-41b`, the second rerunning one job whose time
limit did not fit its window): metaworld-mjx alone on a locked L40S (GPU 2) with
6 locked host cores, Meta-World 3.1.2 on C MuJoCo 4.1 on locked cores, the same
13 tasks, sizes and repeats as on 3.10 below. Raw rows:
`docs/data/speed-gpu-c822522.jsonl` (both modes), `speed-cpu-c822522.jsonl`,
`patch-cost-gpu-c822522.jsonl`, `train-cost-c822522.jsonl`.

Median over the 13 tasks (range in brackets):

| Envs | metaworld-mjx 4.1 against 3.10, default mode | Deterministic mode against default, 4.1 |
|---:|---|---|
| 1 | 1.39x (1.27-1.49) | 0.54x (0.53-0.61) |
| 16 | 1.37x (1.29-2.24) | 0.57x (0.51-0.64) |
| 256 | 1.56x (1.31-2.46) | 0.51x (0.41-0.70) |
| 1,024 | 1.62x (1.28-2.38) | 0.49x (0.39-0.69) |
| 4,096 | 1.63x (1.19-2.19) | 0.44x (0.41-0.64) |

- At 4,096 envs the default mode runs 210,453 (handle-press-side-v3) to 546,346
  (door-close-v3) steps/s; deterministic, 133,784 to 229,219.
- Meta-World on C 4.1 steps 1.1-1.2x faster than on C 3.10 (one process:
  reach-v3 3,278 against 2,777 steps/s, pick-place-v3 1,614 against 1,468).
- The two remaining patches cost nothing measurable: pick-place-v3 and
  bin-picking-v3 at 256 envs move by at most 1.5% with either or both off.
- SAC (Ajax's defaults, 2 x 50k steps, hours per 100k steps, second chunk):
  metaworld-mjx 0.075 (door-close-v3) and 0.080 (handle-press-side-v3) on
  about 1.1 cores, against 0.117 and 0.154 on 3.10; Meta-World 0.236 and
  0.228 on about 4 cores, unchanged.

### On MuJoCo 3.10, at `973aff4`

Measured on MuJoCo 3.10 at `973aff4` (Meta-World on C 3.10, the port on Warp
3.10 with five patches). Timed on bob in windows the owner approved
(labd plans `2026-12-15-mwmjx-speed-4`, `-5`, `-6`), at `973aff4`: metaworld-mjx
alone on a locked NVIDIA L40S with 6 locked host cores, Meta-World 3.1.2 on
locked CPU cores (an L3 group of 6 cores each, SMT siblings idle). Raw rows:
`docs/data/speed-gpu-973aff4.jsonl`, `speed-cpu-973aff4.jsonl`,
`patch-cost-gpu-973aff4.jsonl`, `train-cost-973aff4.jsonl` (`tools/speed.py`,
`tools/train_cost.py`). Each rate is the median of 3 repeats of 1,000 steps
after compiling and warming up, the expert's goals drawn as MT1's.

Environment steps per second (all envs together):

| Task | metaworld-mjx, 1 env | 16 | 256 | 1,024 | 4,096 | Meta-World, 1 env | Meta-World, best async (1, 16 or 32 processes) | 4,096 envs against best async |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reach-v3 | 330 | 3,810 | 34,178 | 111,674 | 285,267 | 2,777 | 12,335 | 23x |
| push-v3 | 330 | 3,798 | 33,864 | 111,416 | 284,455 | 1,460 | 11,045 | 26x |
| pick-place-v3 | 330 | 3,846 | 34,167 | 112,324 | 284,321 | 1,468 | 10,216 | 28x |
| door-open-v3 | 448 | 4,011 | 19,889 | 53,623 | 145,988 | 3,174 | 14,136 | 10x |
| drawer-open-v3 | 458 | 5,688 | 42,633 | 106,820 | 245,143 | 4,635 | 17,782 | 14x |
| drawer-close-v3 | 448 | 4,333 | 31,360 | 84,284 | 221,415 | 4,339 | 16,687 | 13x |
| button-press-topdown-v3 | 455 | 6,468 | 63,189 | 178,374 | 349,421 | 4,854 | 17,433 | 20x |
| peg-insert-side-v3 | 438 | 5,856 | 48,676 | 154,340 | 367,736 | 2,656 | 13,438 | 27x |
| window-open-v3 | 452 | 6,156 | 40,645 | 96,368 | 208,004 | 4,704 | 18,442 | 11x |
| window-close-v3 | 450 | 6,361 | 68,767 | 145,872 | 291,808 | 4,451 | 17,987 | 16x |
| handle-press-side-v3 | 401 | 2,215 | 10,943 | 32,397 | 96,256 | 4,932 | 16,102 | 6x |
| door-close-v3 | 453 | 6,458 | 72,226 | 222,276 | 375,497 | 3,285 | 15,764 | 24x |
| stick-pull-v3 | 359 | 4,882 | 42,111 | 98,497 | 199,838 | 1,417 | 12,301 | 16x |

One metaworld-mjx environment is slower than one Meta-World environment
(330 to 458 steps/s against 1,417 to 4,932): a step is a GPU launch. From
16 environments on it is faster, and at 4,096 it is 6 to 28 times the best
Meta-World ran on 32 processes. handle-press-side-v3 is the slowest task on
the GPU and among the fastest on the CPU.

**The cost of this fork's Warp patches** (pick-place-v3 and bin-picking-v3,
256 envs, each patch left out in turn): on pick-place-v3, 34,167 steps/s
with every patch, 50,241 without the multi-point contact search, 36,228
without the GJK patch, 34,052 without the box-box patch, 35,090 without the
margins patch, 50,748 without all four. The multi-point search (the
contacts C MuJoCo finds and Warp did not) costs about a third of the rate
there; the others cost nothing measurable. On bin-picking-v3 no patch costs
anything measurable (53,278 to 53,997 steps/s). On 4.1 two patches remain
(`warp_flush`, `warp_cylinder_edge`); their cost is not measured.

**SAC's training cost** (Ajax's SAC with its defaults, 1 env, seed 1, 2
chunks of 50,000 steps, no evaluation; door-close-v3 and
handle-press-side-v3): Meta-World 0.19 to 0.24 h per 100,000 steps, using
4.0 to 4.3 cores (measured: the run's thread settings did not hold it to
one); metaworld-mjx 0.12 to 0.15 h per 100,000 steps on the L40S, using 1.1
host cores. With one environment SAC is bound by the agent, not the physics,
on both sides.

## Learning: SAC from scratch, stage 1

Ajax's SAC with Ajax's default settings, trained from scratch on each side, 1
environment, 1,000,000 steps, on the 10 MT10 tasks; every 10,000 steps from
20,000, 10 evaluation episodes. Meta-World 3.1.2 runs on C MuJoCo 4.1 on the
CPU (one process a seed); metaworld-mjx on the L40S, 5 seeds a process.
Stage 1 is 5 seeds a side and task, seeds 0 to 4. The summaries are fixed
before the runs (tools/plot_curves.py): interquartile means (IQM) over seeds
with 95% percentile bootstrap intervals, a seed's final value the seed's mean over the last 10 evaluations, and the return's margin of ±5% of Meta-World's IQM.
Stage 1 measures the spread that sizes stage 2 (tools/curves_jobs.py); stage 1's "undecided" verdicts are what 5 seeds can tell, not results.

Pins: metaworld-mjx `2991d58` (MuJoCo 4.1; before `285bbc8`, a commit that moves
peg-insert-side's peg head by 10 µm at reset) with Ajax `036edc4`; 42 of the
50 Meta-World runs at the same pins, the other 8 (window-close-v3 and
window-open-v3) at `8c320f0` with Ajax `140df8fa`, whose replay layout leaves
SAC's maths unchanged. Raw records: `data/curves-stage1-2991d58.jsonl`.

![SAC learning curves on the 10 MT10 tasks: IQM over 5 seeds a side, with
95% bands](curves-light.png)

| Task | Meta-World | metaworld-mjx | Return, metaworld-mjx over Meta-World (95% CI) | Within ±5% | Seeds a side for 80% power |
|---|---|---|---|---|---|
| button-press-topdown-v3 | 3,769 | 3,768 | -0.0% (-1.7% to +6.3%) | undecided | 10 |
| door-open-v3 | 4,441 | 4,507 | +1.5% (-1.5% to +5.2%) | undecided | 6 |
| drawer-close-v3 | 4,807 | 4,830 | +0.5% (-1.4% to +2.7%) | within | 2 |
| drawer-open-v3 | 2,626 | 2,622 | -0.1% (-29.4% to +0.6%) | undecided | > 100 |
| peg-insert-side-v3 | 2,289 | 1,677 | -26.7% (-95.7% to +171.5%) | undecided | > 100 |
| pick-place-v3 | 30 | 8 | -72.8% (-98.7% to +94.5%) | undecided | > 100 |
| push-v3 | 101 | 159 | +57.0% (-68.3% to +1357.2%) | undecided | > 100 |
| reach-v3 | 4,824 | 4,847 | +0.5% (-0.4% to +2.8%) | within | 2 |
| window-close-v3 | 4,414 | 4,288 | -2.8% (-9.7% to +9.4%) | undecided | 45 |
| window-open-v3 | 4,428 | 4,413 | -0.3% (-1.7% to +3.1%) | within | 2 |

| Task | Success, Meta-World | Success, metaworld-mjx | Difference, points (95% CI) |
|---|---|---|---|
| button-press-topdown-v3 | 1.00 | 1.00 | +0.0 (+0.0 to +0.0) |
| door-open-v3 | 1.00 | 1.00 | +0.0 (-0.7 to +2.0) |
| drawer-close-v3 | 1.00 | 1.00 | +0.0 (-0.7 to +0.0) |
| drawer-open-v3 | 0.01 | 0.00 | -1.0 (-67.7 to +0.0) |
| peg-insert-side-v3 | 0.39 | 0.13 | -26.3 (-83.3 to +17.0) |
| pick-place-v3 | 0.00 | 0.00 | +0.0 (-15.3 to +1.0) |
| push-v3 | 0.02 | 0.04 | +1.7 (-3.7 to +12.7) |
| reach-v3 | 0.97 | 0.99 | +2.3 (-2.0 to +8.7) |
| window-close-v3 | 1.00 | 1.00 | +0.0 (+0.0 to +2.0) |
| window-open-v3 | 1.00 | 1.00 | +0.0 (+0.0 to +0.0) |

So far: no task's return lies outside the margin; 3 returns lie within the margin. Where
SAC solves a task on both sides (6 tasks) the curves overlap from start to
end. On drawer-open, pick-place and push SAC rarely succeeds on either side
at 1,000,000 steps, and a few lucky seeds make the return's spread too wide
for ±5% at any affordable count. Peg-insert-side is learned later and less
often on metaworld-mjx in these 5 seeds (success IQM 0.13 against 0.39); the success interval holds zero, and whether the gap is real is stage 2's question.
Cost: a Meta-World seed took 2.6 h (median) on 2 cores and at most 3.3 GB of
RAM; a metaworld-mjx process of 5 seeds 10.8 h on a shared L40S, 14.2 GB of
RAM and 1.8 GB of GPU memory.

## Not checked yet

- Learning, stage 2: the seeds stage 1's spread asks for (above).
- The MT and ML benchmarks' goals and task lists are checked (test suite); a
  learning comparison on them is not.
- Long open-loop drift beyond 500 steps; more than 8 episodes of drift.
- Deterministic mode at 1,024 worlds or more (upstream issue 2090), and on
  tasks other than reach, push and drawer-open.

## Rerunning

```bash
uv run python tools/one_step.py --task pick-place-v3 --episodes 10 --every 10 --out rows.jsonl
uv run python tools/same_policy.py --task pick-place-v3 --episodes 256 --config default metaworld --out rows.jsonl
uv run python tools/report.py rows.jsonl
uv run python tools/mujoco_versions.py compare a.jsonl b.jsonl
```

Without a GPU, prefix `JAX_PLATFORMS=cpu` (slow: the CPU rows took minutes a
task). Two pitfalls when making a second Meta-World environment for
`mujoco_versions.py`:

- A clean venv with `metaworld==3.1.2` does not import: gymnasium's MuJoCo
  environments import `packaging`, which neither package declares. Install
  `packaging` beside them.
- `uv pip install` run inside this repository applies `pyproject.toml`'s
  `override-dependencies` (`mujoco==4.1.*`) even into another venv, so a venv
  meant for MuJoCo 3.3.0 gets 4.1. Build it outside the project with
  `--no-config` and assert `mujoco.__version__`.

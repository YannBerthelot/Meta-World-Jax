# How it is checked

Meta-World 3.1.2, on MuJoCo's C library (MuJoCo 3.10, float64, CPU), is the
reference. metaworld-mjx runs on MuJoCo Warp, float32, on an NVIDIA GPU. Every
number below comes from a tool in `tools/` (raw rows in `docs/data/`, tables
from `tools/report.py` where it applies) or from a test in `tests/`.

**Where this ran.** The full recheck is at commit `973aff4`, on bob: one
NVIDIA L40S for MuJoCo Warp, C MuJoCo on the CPU, JAX 0.12.1, warp-lang
1.13.0, MuJoCo 3.10.0, Meta-World 3.1.2. A few checks (the stage-by-stage diff
on 50 tasks, the reset survey) ran on the CPU at earlier commits; each section
says which. The raw rows record their commit, device and versions.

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

On bob's GPU, the whole suite with the slow tier: **556 passed, 23 skipped,
0 failed**, in 47 minutes, at `973aff4` (recorded in the message of commit
`617465f`; no log file is kept). By contract:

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
- **The Warp patches** (`test_warp_multiccd.py`, `test_warp_gjk_phase.py`,
  `test_warp_boxbox.py`, `test_warp_margins.py`, `test_warp_weld.py`):
  contacts and weld rows against C MuJoCo's, pose by pose. Each patch's
  commit says its test fails with the patch off.
- **MT and ML benchmarks** (`tests/test_mt_benchmarks.py`): task lists and
  order, goal draws, the task drawn at autoreset, `final_obs`, against
  Meta-World's.

One test only fails on a GPU: the fixed-geometry check on 8 vmapped resets
(`test_static_geoms.py`), which catches the TF32 rounding fixed in c5fc753. A
CPU run passes it either way, so CPU CI cannot see that bug.

## One step from Meta-World's states

`tools/one_step.py`, `docs/data/one-step-gpu-973aff4.jsonl`. Meta-World's
scripted expert runs fully observable from a frozen reset vector. Every 10th
step of 500, in 10 episodes a task, its state (joint positions and velocities,
the mocap target, the solver's warm start, the previous observation) is
copied into metaworld-mjx, after metaworld-mjx's reset from the same vector,
and both take the expert's action once. That is 500 states a task and 25,000
a solver setting; many have contacts (grasps, pushes, insertions). Both
solver settings were run; the numbers below are `default` (`make()`'s 6
Newton and 6 line-search iterations), and `metaworld` (50 and 50) differs in
no figure quoted here beyond the last digit.

Over the 25,000 states, against the earlier GPU recheck at `9b22bb9` (same
tool, same seeds):

| | `9b22bb9` | `973aff4` |
|---|---:|---:|
| Success flag disagrees, states of 25,000 | 263 | 1 (pick-out-of-hole-v3) |
| Largest hand gap, m | 1.6e-2 | 1.7e-3 (door-unlock-v3) |
| Largest objects gap, observation units | 3.9e-2 | 3.0e-3 (coffee-pull-v3) |
| Reward gap, median over tasks of the task's median | 2.9e-5 | 7.6e-8 |
| Largest single reward gap | 9.9 | 2.9 (bin-picking-v3) |
| Reset, first observation, median over tasks of the task's largest gap | 1.8e-4 | 2.0e-7 |

The reset's largest gap is on disassemble-v3 (0.56): Meta-World's second
reset leaves the peg knocking the nut, and float32 Warp knocks it a little
differently (reset section below). The next largest is 8.3e-5 (dial-turn-v3,
drawer-open-v3). Seven tasks have a single-state reward gap above 0.01:
button-press-wall-v3, button-press-topdown-v3, disassemble-v3,
door-unlock-v3, bin-picking-v3, button-press-topdown-wall-v3 and
shelf-place-v3; each is one state where a small physical difference crosses
one of the reward's thresholds, and the medians are below 1e-3.

<details>
<summary>Per task, default solver</summary>

Gaps are the largest over the task's 500 states (observation: per part, in
the observation's units, metres for positions; reward: largest and median, in
reward units); the last column counts success-flag disagreements.

| Task | States | Reset gap | Hand | Gripper | Objects | Reward gap max | median | Success disagrees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| assembly-v3 | 500 | 7e-08 | 3e-07 | 1e-06 | 3e-07 | 9.1e-06 | 0 | 0/500 |
| basketball-v3 | 500 | 2e-07 | 4e-05 | 1e-05 | 2e-04 | 2.4e-05 | 0 | 0/500 |
| bin-picking-v3 | 500 | 1e-07 | 2e-05 | 5e-04 | 3e-03 | 2.9 | 0 | 0/500 |
| box-close-v3 | 500 | 1e-06 | 7e-05 | 6e-06 | 1e-04 | 0.0028 | 4e-06 | 0/500 |
| button-press-topdown-v3 | 500 | 2e-07 | 9e-04 | 3e-04 | 1e-03 | 0.089 | 0.0007 | 0/500 |
| button-press-topdown-wall-v3 | 500 | 2e-07 | 1e-03 | 0e+00 | 9e-04 | 0.011 | 0.0001 | 0/500 |
| button-press-v3 | 500 | 4e-08 | 6e-04 | 1e-03 | 4e-04 | 0.0033 | 3e-05 | 0/500 |
| button-press-wall-v3 | 500 | 4e-08 | 1e-04 | 2e-05 | 3e-04 | 0.038 | 1e-05 | 0/500 |
| coffee-button-v3 | 500 | 1e-07 | 2e-04 | 5e-05 | 2e-04 | 0.00075 | 8e-07 | 0/500 |
| coffee-pull-v3 | 500 | 1e-05 | 2e-04 | 1e-03 | 3e-03 | 0.0061 | 0 | 0/500 |
| coffee-push-v3 | 500 | 1e-05 | 6e-06 | 5e-04 | 9e-04 | 0.002 | 0 | 0/500 |
| dial-turn-v3 | 500 | 8e-05 | 1e-05 | 1e-06 | 2e-06 | 0.00019 | 2e-06 | 0/500 |
| disassemble-v3 | 500 | 6e-01 | 5e-05 | 3e-04 | 5e-04 | 0.015 | 0 | 0/500 |
| door-close-v3 | 500 | 1e-07 | 3e-04 | 1e-06 | 5e-05 | 0.00023 | 0 | 0/500 |
| door-lock-v3 | 500 | 7e-05 | 6e-05 | 0e+00 | 1e-04 | 0.00097 | 6e-07 | 0/500 |
| door-open-v3 | 500 | 1e-07 | 4e-04 | 6e-05 | 3e-04 | 0.0049 | 0 | 0/500 |
| door-unlock-v3 | 500 | 1e-07 | 2e-03 | 3e-05 | 1e-04 | 0.051 | 2e-06 | 0/500 |
| drawer-close-v3 | 500 | 1e-07 | 3e-07 | 1e-06 | 7e-08 | 1.2e-05 | 0 | 0/500 |
| drawer-open-v3 | 500 | 8e-05 | 5e-07 | 0e+00 | 7e-07 | 2.9e-05 | 3e-06 | 0/500 |
| faucet-close-v3 | 500 | 2e-07 | 4e-07 | 2e-06 | 5e-07 | 8.6e-06 | 0 | 0/500 |
| faucet-open-v3 | 500 | 6e-05 | 3e-07 | 1e-06 | 1e-06 | 9.2e-06 | 0 | 0/500 |
| hammer-v3 | 500 | 4e-07 | 3e-05 | 1e-05 | 1e-04 | 0.0018 | 0 | 0/500 |
| hand-insert-v3 | 500 | 1e-07 | 4e-06 | 2e-04 | 3e-04 | 0.00018 | 0 | 0/500 |
| handle-press-side-v3 | 500 | 7e-05 | 2e-04 | 1e-06 | 4e-05 | 0.0028 | 3e-05 | 0/500 |
| handle-press-v3 | 500 | 2e-05 | 1e-04 | 4e-05 | 2e-05 | 0.0023 | 1e-06 | 0/500 |
| handle-pull-side-v3 | 500 | 1e-06 | 1e-04 | 2e-04 | 1e-06 | 0.0012 | 5e-07 | 0/500 |
| handle-pull-v3 | 500 | 7e-05 | 2e-04 | 9e-06 | 9e-06 | 7.2e-05 | 0 | 0/500 |
| lever-pull-v3 | 500 | 6e-05 | 7e-04 | 2e-04 | 1e-03 | 0.0062 | 8e-07 | 0/500 |
| peg-insert-side-v3 | 500 | 8e-08 | 8e-05 | 3e-04 | 3e-04 | 7.7e-06 | 0 | 0/500 |
| peg-unplug-side-v3 | 500 | 2e-07 | 1e-04 | 8e-05 | 5e-04 | 0.0042 | 9e-07 | 0/500 |
| pick-out-of-hole-v3 | 500 | 2e-07 | 1e-06 | 1e-04 | 3e-04 | 0.0037 | 0 | 1/500 |
| pick-place-v3 | 500 | 8e-06 | 1e-05 | 1e-03 | 2e-03 | 0.001 | 0 | 0/500 |
| pick-place-wall-v3 | 500 | 8e-06 | 5e-05 | 6e-04 | 9e-04 | 0.00047 | 0 | 0/500 |
| plate-slide-back-side-v3 | 500 | 1e-07 | 4e-07 | 8e-07 | 2e-07 | 1.8e-06 | 1e-07 | 0/500 |
| plate-slide-back-v3 | 500 | 1e-07 | 4e-07 | 0e+00 | 7e-08 | 2e-06 | 4e-07 | 0/500 |
| plate-slide-side-v3 | 500 | 1e-07 | 2e-05 | 1e-06 | 5e-06 | 0.00032 | 4e-07 | 0/500 |
| plate-slide-v3 | 500 | 1e-07 | 5e-04 | 0e+00 | 1e-07 | 2.1e-06 | 0 | 0/500 |
| push-back-v3 | 500 | 2e-07 | 8e-06 | 2e-04 | 7e-05 | 1.5e-05 | 1e-08 | 0/500 |
| push-v3 | 500 | 8e-06 | 2e-05 | 4e-04 | 4e-04 | 0.001 | 0 | 0/500 |
| push-wall-v3 | 500 | 8e-06 | 2e-05 | 6e-04 | 8e-04 | 0.00064 | 0 | 0/500 |
| reach-v3 | 500 | 8e-06 | 3e-07 | 1e-06 | 5e-06 | 1e-05 | 0 | 0/500 |
| reach-wall-v3 | 500 | 5e-06 | 3e-07 | 1e-06 | 1e-04 | 9.1e-06 | 0 | 0/500 |
| shelf-place-v3 | 500 | 1e-07 | 7e-04 | 3e-04 | 1e-03 | 0.012 | 5e-07 | 0/500 |
| soccer-v3 | 500 | 1e-07 | 2e-04 | 6e-06 | 5e-04 | 0.0015 | 2e-07 | 0/500 |
| stick-pull-v3 | 500 | 2e-05 | 3e-04 | 3e-04 | 1e-03 | 0.00058 | 2e-07 | 0/500 |
| stick-push-v3 | 500 | 1e-05 | 9e-07 | 1e-04 | 1e-03 | 4.5e-05 | 1e-07 | 0/500 |
| sweep-into-v3 | 500 | 1e-07 | 4e-04 | 4e-04 | 8e-04 | 0.0033 | 1e-06 | 0/500 |
| sweep-v3 | 500 | 2e-07 | 3e-07 | 1e-06 | 8e-07 | 0.00012 | 0 | 0/500 |
| window-close-v3 | 500 | 6e-05 | 8e-04 | 1e-06 | 4e-06 | 0.0051 | 1e-06 | 0/500 |
| window-open-v3 | 500 | 6e-05 | 2e-04 | 2e-06 | 1e-06 | 0.0032 | 2e-06 | 0/500 |

</details>

## Meta-World's scripted expert, 256 episodes a side

`tools/same_policy.py`, `docs/data/same-policy-gpu-973aff4.jsonl`. The same
deterministic expert (`metaworld.policies`) runs 256 episodes of 500 steps on
each side, fully observable, from each side's own reset draws (Meta-World's
drawn and frozen, as its benchmarks do), on all 50 tasks and both solver
settings. A success is success at any step, as Meta-World counts it.

**Headline (default solver; 90% intervals, 50 tasks).**

| | `9b22bb9` | `973aff4` |
|---|---:|---:|
| Success equivalent within ±5 points | 41 | **45** |
| Success, no difference found | 3 | 5 |
| Success, different | 6 | **0** |
| Return equivalent within ±5% | 25 | **40** |
| Return, no difference found | 5 | 7 |
| Return, different | 20 | **3** |

The `metaworld` solver (50 and 50) gives the same success counts (45, 5, 0)
and 39 equivalent, 8 no difference found and 3 different on returns: the
extra one is disassemble-v3, whose lower bound is -5.006%. The two settings
differ in which task is "no difference found" on success (box-close-v3 on
`default`, disassemble-v3 on `metaworld`) and otherwise give the same
verdicts.

Five of the 50 tasks being "different" on returns would be about what chance
alone gives at 90%; we see 3. The three:

| Task | Return difference, 90% CI | One step from Meta-World's states | Meta-World's own spread, MuJoCo 3.3.0 to 3.10 |
|---|---|---|---|
| push-back-v3 | -10.4% (-19.7% to -1.1%) | reward gap max 1.5e-5, median 1e-8 | +1.9% |
| stick-pull-v3 | -15.1% (-25.4% to -4.8%) | reward gap max 5.8e-4, median 2e-7 | -32.9% |
| window-open-v3 | -2.7% (-5.3% to -0.1%) | reward gap max 3.2e-3, median 2e-6 | +0.9% |

stick-pull-v3's gap is inside Meta-World's own spread across MuJoCo releases.
window-open-v3's interval excludes 0 by 0.1% and lies inside the ±5% margin
except for its lower end (-5.3%). push-back-v3 has no such context: one step
agrees to 1.5e-5, success is 253 of 256 on both sides, and median steps to
success are 89 against 84. **Open**, cause not found.

Where success is "no difference found" (box-close-v3, door-open-v3, soccer-v3,
stick-pull-v3, sweep-into-v3 on `default`), the experts succeed 85-95% of the
time and 256 episodes do not show ±5 points: the intervals contain 0 and run
to +0.05 to +0.10. None is "different". Where returns are "no difference
found" (box-close-v3, coffee-push-v3, lever-pull-v3, plate-slide-back-side-v3,
shelf-place-v3, soccer-v3, sweep-into-v3), the episodes a side that ±5% would
take are 534, 1,612, 407, 443, 116, 380 and 1,646 (the last column of the
per-task table). That is a floor (an interval as wide as the margin); 80%
power at a true difference of 0 needs about 3.2 times as many.

Median steps to first success agree within 4 steps on all but two tasks:
disassemble-v3 (116 against 125; 109 on the `metaworld` solver) and
push-back-v3 (89 against 84, both solvers).

<details>
<summary>Before and after, against the earlier GPU recheck at <code>9b22bb9</code> (default solver)</summary>

Same tool, 256 episodes, seed 0. Made by comparing the two files' rows with
the verdict rules above. Between the two commits: Warp's multi-point search
for convex pairs, GJK start rules, C 3.10's box-box, the gripper margins kept,
the weld reference acceleration, Meta-World's reset sequence, and
task fixes (see CHANGELOG.md).

| Task | Success, Meta-World / metaworld-mjx (count of 256), 9b22bb9 → 973aff4 | Success verdict ±5 points, 9b22bb9 → 973aff4 | Return difference, % of Meta-World, 9b22bb9 → 973aff4 | Return verdict ±5%, 9b22bb9 → 973aff4 | Steps to success, median, Meta-World / metaworld-mjx, 973aff4 |
|---|---|---|---|---|---|
| assembly-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.0% → +0.0% | equivalent → equivalent | 89.0/89.0 |
| basketball-v3 | 248/245 → 248/245 | equivalent → equivalent | +0.1% → -0.7% | equivalent → equivalent | 91.0/92.0 |
| bin-picking-v3 | 256/256 → 256/256 | equivalent → equivalent | -17.4% → -0.7% | different → equivalent | 118.0/117.0 |
| box-close-v3 | 225/251 → 225/224 | different → no difference found | -7.4% → -0.7% | different → no difference found | 107.0/108.0 |
| button-press-topdown-v3 | 256/256 → 256/256 | equivalent → equivalent | +2.6% → +0.7% | equivalent → equivalent | 66.0/65.0 |
| button-press-topdown-wall-v3 | 256/256 → 256/256 | equivalent → equivalent | +174877.7% → -0.1% | different → equivalent | 57.0/57.0 |
| button-press-v3 | 256/256 → 256/256 | equivalent → equivalent | +9.6% → -0.4% | different → equivalent | 60.0/60.0 |
| button-press-wall-v3 | 250/246 → 250/245 | equivalent → equivalent | +34.1% → -0.8% | different → equivalent | 64.0/65.0 |
| coffee-button-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.3% → -0.6% | equivalent → equivalent | 36.0/36.0 |
| coffee-pull-v3 | 256/256 → 256/256 | equivalent → equivalent | +1.8% → +0.1% | equivalent → equivalent | 86.0/85.0 |
| coffee-push-v3 | 256/256 → 256/256 | equivalent → equivalent | +63.0% → -0.8% | different → no difference found | 57.0/57.0 |
| dial-turn-v3 | 256/255 → 256/256 | equivalent → equivalent | -4.2% → -0.5% | equivalent → equivalent | 72.0/71.0 |
| disassemble-v3 | 241/256 → 241/239 | different → equivalent | -10.8% → -0.3% | different → equivalent | 116.0/125.0 |
| door-close-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → +0.1% | equivalent → equivalent | 69.0/68.0 |
| door-lock-v3 | 256/256 → 256/256 | equivalent → equivalent | -1.1% → +0.1% | equivalent → equivalent | 117.5/118.0 |
| door-open-v3 | 249/243 → 249/243 | no difference found → no difference found | -1.4% → -1.5% | equivalent → equivalent | 80.0/80.0 |
| door-unlock-v3 | 256/256 → 256/256 | equivalent → equivalent | +2.2% → +2.2% | equivalent → equivalent | 43.0/43.0 |
| drawer-close-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → -0.0% | equivalent → equivalent | 79.0/79.0 |
| drawer-open-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.6% → +0.0% | equivalent → equivalent | 88.0/88.0 |
| faucet-close-v3 | 256/256 → 256/256 | equivalent → equivalent | +6.7% → -0.3% | different → equivalent | 65.0/65.0 |
| faucet-open-v3 | 256/256 → 256/256 | equivalent → equivalent | -1.1% → -0.3% | equivalent → equivalent | 59.0/59.0 |
| hammer-v3 | 256/256 → 256/256 | equivalent → equivalent | -34.7% → +0.7% | different → equivalent | 65.0/66.0 |
| hand-insert-v3 | 256/255 → 256/256 | equivalent → equivalent | +1.4% → +0.9% | equivalent → equivalent | 58.0/58.0 |
| handle-press-side-v3 | 256/256 → 256/256 | equivalent → equivalent | -1.7% → -1.4% | equivalent → equivalent | 43.0/42.0 |
| handle-press-v3 | 256/256 → 256/256 | equivalent → equivalent | +13.5% → -1.2% | different → equivalent | 29.5/31.0 |
| handle-pull-side-v3 | 256/256 → 256/256 | equivalent → equivalent | -1.7% → -0.4% | equivalent → equivalent | 78.0/77.0 |
| handle-pull-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.8% → -0.1% | equivalent → equivalent | 104.0/105.0 |
| lever-pull-v3 | 256/256 → 256/256 | equivalent → equivalent | -5.5% → -3.4% | no difference found → no difference found | 80.0/81.0 |
| peg-insert-side-v3 | 215/234 → 252/254 | different → equivalent | +6.8% → +0.5% | different → equivalent | 74.0/77.0 |
| peg-unplug-side-v3 | 253/250 → 253/253 | equivalent → equivalent | -2.0% → +0.6% | no difference found → equivalent | 93.0/93.0 |
| pick-out-of-hole-v3 | 256/256 → 256/256 | equivalent → equivalent | -35.5% → -0.1% | different → equivalent | 115.0/116.0 |
| pick-place-v3 | 256/256 → 256/256 | equivalent → equivalent | -3.7% → +0.1% | equivalent → equivalent | 53.0/52.0 |
| pick-place-wall-v3 | 255/255 → 255/256 | equivalent → equivalent | -0.8% → +1.6% | equivalent → equivalent | 86.0/84.0 |
| plate-slide-back-side-v3 | 256/256 → 256/256 | equivalent → equivalent | +12.0% → -5.3% | different → no difference found | 45.5/45.0 |
| plate-slide-back-v3 | 256/0 → 256/256 | different → equivalent | -75.4% → +0.1% | different → equivalent | 54.5/56.0 |
| plate-slide-side-v3 | 256/239 → 256/256 | different → equivalent | +12.2% → +0.2% | different → equivalent | 48.0/48.0 |
| plate-slide-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.5% → -0.2% | equivalent → equivalent | 51.0/51.0 |
| push-back-v3 | 253/256 → 253/253 | equivalent → equivalent | -1.1% → -10.4% | no difference found → different | 89.0/84.0 |
| push-v3 | 256/256 → 256/256 | equivalent → equivalent | -7.5% → +2.1% | different → equivalent | 60.5/60.0 |
| push-wall-v3 | 256/256 → 256/256 | equivalent → equivalent | -2.7% → +0.1% | equivalent → equivalent | 80.0/80.0 |
| reach-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.0% → +0.0% | equivalent → equivalent | 47.0/45.5 |
| reach-wall-v3 | 256/256 → 256/256 | equivalent → equivalent | +0.1% → +0.1% | equivalent → equivalent | 47.0/45.0 |
| shelf-place-v3 | 256/250 → 256/256 | equivalent → equivalent | -6.6% → -2.0% | different → no difference found | 90.5/90.0 |
| soccer-v3 | 228/244 → 228/223 | different → no difference found | +8.0% → -4.3% | different → no difference found | 74.5/70.0 |
| stick-pull-v3 | 238/243 → 238/243 | no difference found → no difference found | -0.7% → -15.1% | no difference found → different | 108.0/106.0 |
| stick-push-v3 | 256/256 → 256/255 | equivalent → equivalent | +38.9% → -0.5% | different → equivalent | 33.0/32.0 |
| sweep-into-v3 | 231/238 → 231/234 | no difference found → no difference found | -2.7% → +7.6% | no difference found → no difference found | 55.0/54.0 |
| sweep-v3 | 256/256 → 256/256 | equivalent → equivalent | -0.2% → +0.0% | equivalent → equivalent | 87.5/88.0 |
| window-close-v3 | 256/256 → 256/256 | equivalent → equivalent | +1.7% → -0.5% | equivalent → equivalent | 80.0/80.0 |
| window-open-v3 | 256/256 → 256/256 | equivalent → equivalent | -3.2% → -2.7% | different → different | 88.0/87.0 |

</details>

<details>
<summary>Per task, default solver: the interval tables</summary>

Returns in percent of Meta-World's mean; "episodes a side for ±5%" is the
floor described above.

| Task | Solver | Success, Meta-World | Success, metaworld-mjx | Difference, 90% CI | Verdict, run's margin | Verdict, ±5 points | Steps to success (median) |
|---|---|---:|---:|---|---|---|---|
| assembly-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 89.0 / 89.0 |
| button-press-wall-v3 | default | 250/256 | 245/256 | -0.05 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 64.0 / 65.0 |
| coffee-pull-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 86.0 / 85.0 |
| door-open-v3 | default | 249/256 | 243/256 | -0.05 to +0.01 | equivalent within ±10 points | no difference found | 80.0 / 80.0 |
| faucet-open-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 59.0 / 59.0 |
| handle-pull-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 104.0 / 105.0 |
| pick-out-of-hole-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 115.0 / 116.0 |
| plate-slide-side-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 48.0 / 48.0 |
| reach-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 47.0 / 45.5 |
| stick-push-v3 | default | 256/256 | 255/256 | -0.02 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 33.0 / 32.0 |
| basketball-v3 | default | 248/256 | 245/256 | -0.04 to +0.02 | equivalent within ±10 points | equivalent within ±5 points | 91.0 / 92.0 |
| button-press-topdown-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 66.0 / 65.0 |
| disassemble-v3 | default | 241/256 | 239/256 | -0.04 to +0.03 | equivalent within ±10 points | equivalent within ±5 points | 116.0 / 125.0 |
| door-unlock-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 43.0 / 43.0 |
| hammer-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 65.0 / 66.0 |
| hand-insert-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 58.0 / 58.0 |
| pick-place-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 53.0 / 52.0 |
| plate-slide-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 51.0 / 51.0 |
| reach-wall-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 47.0 / 45.0 |
| sweep-into-v3 | default | 231/256 | 234/256 | -0.03 to +0.05 | equivalent within ±10 points | no difference found | 55.0 / 54.0 |
| bin-picking-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 118.0 / 117.0 |
| button-press-topdown-wall-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 57.0 / 57.0 |
| dial-turn-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 72.0 / 71.0 |
| drawer-close-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 79.0 / 79.0 |
| handle-press-side-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 43.0 / 42.0 |
| lever-pull-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 80.0 / 81.0 |
| pick-place-wall-v3 | default | 255/256 | 256/256 | -0.01 to +0.02 | equivalent within ±10 points | equivalent within ±5 points | 86.0 / 84.0 |
| push-back-v3 | default | 253/256 | 253/256 | -0.02 to +0.02 | equivalent within ±10 points | equivalent within ±5 points | 89.0 / 84.0 |
| shelf-place-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 90.5 / 90.0 |
| sweep-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 87.5 / 88.0 |
| box-close-v3 | default | 225/256 | 224/256 | -0.05 to +0.04 | equivalent within ±10 points | no difference found | 107.0 / 108.0 |
| coffee-button-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 36.0 / 36.0 |
| door-close-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 69.0 / 68.0 |
| drawer-open-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 88.0 / 88.0 |
| handle-press-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 29.5 / 31.0 |
| peg-insert-side-v3 | default | 252/256 | 254/256 | -0.01 to +0.03 | equivalent within ±10 points | equivalent within ±5 points | 74.0 / 77.0 |
| plate-slide-back-side-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 45.5 / 45.0 |
| push-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 60.5 / 60.0 |
| soccer-v3 | default | 228/256 | 223/256 | -0.07 to +0.03 | equivalent within ±10 points | no difference found | 74.5 / 70.0 |
| window-close-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 80.0 / 80.0 |
| button-press-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 60.0 / 60.0 |
| coffee-push-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 57.0 / 57.0 |
| door-lock-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 117.5 / 118.0 |
| faucet-close-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 65.0 / 65.0 |
| handle-pull-side-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 78.0 / 77.0 |
| peg-unplug-side-v3 | default | 253/256 | 253/256 | -0.02 to +0.02 | equivalent within ±10 points | equivalent within ±5 points | 93.0 / 93.0 |
| plate-slide-back-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 54.5 / 56.0 |
| push-wall-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 80.0 / 80.0 |
| stick-pull-v3 | default | 238/256 | 243/256 | -0.02 to +0.06 | equivalent within ±10 points | no difference found | 108.0 / 106.0 |
| window-open-v3 | default | 256/256 | 256/256 | -0.01 to +0.01 | equivalent within ±10 points | equivalent within ±5 points | 88.0 / 87.0 |

| Task | Solver | Return, Meta-World (mean, sd) | Return, metaworld-mjx (mean, sd) | Difference, Welch 90% CI | Verdict, ±5% | Episodes a side for ±5% |
|---|---|---:|---:|---|---|---:|
| assembly-v3 | default | 4310, 34 | 4312, 33 | +0.0% (-0.1% to +0.2%) | equivalent within ±5% | 2 |
| button-press-wall-v3 | default | 3142, 232 | 3116, 257 | -0.8% (-2.0% to +0.3%) | equivalent within ±5% | 14 |
| coffee-pull-v3 | default | 4209, 33 | 4213, 34 | +0.1% (-0.0% to +0.2%) | equivalent within ±5% | 2 |
| door-open-v3 | default | 4402, 424 | 4337, 568 | -1.5% (-3.1% to +0.2%) | equivalent within ±5% | 29 |
| faucet-open-v3 | default | 4137, 142 | 4124, 147 | -0.3% (-0.8% to +0.2%) | equivalent within ±5% | 3 |
| handle-pull-v3 | default | 3994, 115 | 3990, 113 | -0.1% (-0.5% to +0.3%) | equivalent within ±5% | 2 |
| pick-out-of-hole-v3 | default | 3895, 50 | 3891, 50 | -0.1% (-0.3% to +0.1%) | equivalent within ±5% | 2 |
| plate-slide-side-v3 | default | 3783, 527 | 3792, 489 | +0.2% (-1.7% to +2.2%) | equivalent within ±5% | 40 |
| reach-v3 | default | 4839, 21 | 4841, 20 | +0.0% (-0.0% to +0.1%) | equivalent within ±5% | 2 |
| stick-push-v3 | default | 793, 21 | 789, 48 | -0.5% (-1.2% to +0.2%) | equivalent within ±5% | 5 |
| basketball-v3 | default | 4083, 782 | 4055, 871 | -0.7% (-3.6% to +2.3%) | equivalent within ±5% | 90 |
| button-press-topdown-v3 | default | 3661, 283 | 3688, 274 | +0.7% (-0.4% to +1.8%) | equivalent within ±5% | 13 |
| disassemble-v3 | default | 3631, 1048 | 3621, 1074 | -0.3% (-4.5% to +4.0%) | equivalent within ±5% | 185 |
| door-unlock-v3 | default | 3624, 214 | 3703, 215 | +2.2% (+1.3% to +3.0%) | equivalent within ±5% | 8 |
| hammer-v3 | default | 3656, 848 | 3680, 820 | +0.7% (-2.7% to +4.0%) | equivalent within ±5% | 113 |
| hand-insert-v3 | default | 4331, 719 | 4371, 696 | +0.9% (-1.5% to +3.3%) | equivalent within ±5% | 58 |
| pick-place-v3 | default | 4537, 30 | 4540, 31 | +0.1% (-0.0% to +0.2%) | equivalent within ±5% | 2 |
| plate-slide-v3 | default | 4594, 80 | 4585, 102 | -0.2% (-0.5% to +0.1%) | equivalent within ±5% | 2 |
| reach-wall-v3 | default | 4802, 38 | 4808, 35 | +0.1% (+0.0% to +0.2%) | equivalent within ±5% | 2 |
| sweep-into-v3 | default | 1806, 1533 | 1943, 1616 | +7.6% (-5.1% to +20.3%) | no difference found | 1646 |
| bin-picking-v3 | default | 3933, 271 | 3905, 322 | -0.7% (-1.8% to +0.4%) | equivalent within ±5% | 13 |
| button-press-topdown-wall-v3 | default | 2128, 18 | 2126, 18 | -0.1% (-0.2% to -0.0%) | equivalent within ±5% | 2 |
| dial-turn-v3 | default | 4092, 120 | 4072, 134 | -0.5% (-0.9% to -0.0%) | equivalent within ±5% | 3 |
| drawer-close-v3 | default | 4247, 26 | 4246, 25 | -0.0% (-0.1% to +0.1%) | equivalent within ±5% | 2 |
| handle-press-side-v3 | default | 1122, 99 | 1106, 103 | -1.4% (-2.7% to -0.0%) | equivalent within ±5% | 18 |
| lever-pull-v3 | default | 814, 378 | 787, 326 | -3.4% (-9.7% to +2.9%) | no difference found | 407 |
| pick-place-wall-v3 | default | 4197, 776 | 4265, 648 | +1.6% (-0.9% to +4.1%) | equivalent within ±5% | 63 |
| push-back-v3 | default | 476, 301 | 427, 308 | -10.4% (-19.7% to -1.1%) | different | 884 |
| shelf-place-v3 | default | 2584, 592 | 2533, 601 | -2.0% (-5.3% to +1.4%) | no difference found | 116 |
| sweep-v3 | default | 4369, 61 | 4371, 61 | +0.0% (-0.2% to +0.2%) | equivalent within ±5% | 2 |
| box-close-v3 | default | 2862, 1420 | 2842, 1421 | -0.7% (-7.9% to +6.5%) | no difference found | 534 |
| coffee-button-v3 | default | 505, 18 | 502, 18 | -0.6% (-1.1% to -0.0%) | equivalent within ±5% | 3 |
| door-close-v3 | default | 4454, 48 | 4458, 48 | +0.1% (-0.1% to +0.2%) | equivalent within ±5% | 2 |
| drawer-open-v3 | default | 4038, 39 | 4039, 38 | +0.0% (-0.1% to +0.2%) | equivalent within ±5% | 2 |
| handle-press-v3 | default | 1280, 179 | 1264, 210 | -1.2% (-3.5% to +1.0%) | equivalent within ±5% | 51 |
| peg-insert-side-v3 | default | 4264, 537 | 4286, 397 | +0.5% (-1.1% to +2.1%) | equivalent within ±5% | 27 |
| plate-slide-back-side-v3 | default | 1176, 566 | 1113, 494 | -5.3% (-11.9% to +1.2%) | no difference found | 443 |
| push-v3 | default | 4391, 713 | 4483, 494 | +2.1% (+0.1% to +4.1%) | equivalent within ±5% | 43 |
| soccer-v3 | default | 2846, 1198 | 2725, 1186 | -4.3% (-10.4% to +1.9%) | no difference found | 380 |
| window-close-v3 | default | 3568, 126 | 3550, 129 | -0.5% (-1.0% to +0.0%) | equivalent within ±5% | 3 |
| button-press-v3 | default | 507, 15 | 505, 16 | -0.4% (-0.8% to +0.1%) | equivalent within ±5% | 3 |
| coffee-push-v3 | default | 1955, 1696 | 1939, 1678 | -0.8% (-13.4% to +11.8%) | no difference found | 1612 |
| door-lock-v3 | default | 3458, 43 | 3461, 43 | +0.1% (-0.1% to +0.3%) | equivalent within ±5% | 2 |
| faucet-close-v3 | default | 3772, 475 | 3761, 480 | -0.3% (-2.1% to +1.5%) | equivalent within ±5% | 35 |
| handle-pull-side-v3 | default | 3047, 220 | 3036, 210 | -0.4% (-1.4% to +0.7%) | equivalent within ±5% | 11 |
| peg-unplug-side-v3 | default | 1173, 298 | 1180, 267 | +0.6% (-2.9% to +4.1%) | equivalent within ±5% | 127 |
| plate-slide-back-v3 | default | 1147, 79 | 1148, 86 | +0.1% (-0.9% to +1.2%) | equivalent within ±5% | 12 |
| push-wall-v3 | default | 4462, 48 | 4465, 49 | +0.1% (-0.1% to +0.2%) | equivalent within ±5% | 2 |
| stick-pull-v3 | default | 589, 513 | 500, 287 | -15.1% (-25.4% to -4.8%) | different | 1077 |
| window-open-v3 | default | 2180, 386 | 2122, 394 | -2.7% (-5.3% to -0.1%) | different | 70 |

</details>

## Drift: the same actions, open loop

`tools/drift.py`, `docs/data/drift-gpu-973aff4.jsonl`. The same 500 actions
on both sides from the same reset, 8 episodes a task, with Meta-World's
expert's actions and with uniform random ones in [-1, 1]. The gap is in the
observation's objects part (positions and quaternions) at steps 1, 10, 50,
100 and 500.

| Gap in the objects' observation, median over the 50 tasks of the task's median (largest over tasks) | Step 1 | 10 | 50 | 100 | 500 |
|---|---:|---:|---:|---:|---:|
| Expert actions | 2.5e-8 (1.4e-4) | 2.6e-8 (1.8e-4) | 3.3e-7 (1.2e-2) | 4.9e-6 (2.3e-2) | 4.2e-5 (1.6 soccer-v3) |
| Random actions | 2.5e-8 (1.4e-4) | 2.5e-8 (1.8e-4) | 2.9e-8 (1.7e-3) | 2.9e-8 (1.8e-3) | 3.7e-8 (1.4 stick-pull-v3) |

Open loop, contacts decide: with expert actions, 12 tasks have an object that ends up
more than 1 cm from Meta-World's at some step (door-lock-v3 at step 454,
door-unlock-v3 351, faucet-open-v3 347, shelf-place-v3 200, stick-pull-v3 88,
button-press-wall-v3 455, coffee-push-v3 189, faucet-close-v3 305,
lever-pull-v3 272, peg-unplug-side-v3 119, push-back-v3 314, soccer-v3 156,
the earliest episode in each); with random actions, 11 tasks (assembly-v3,
pick-place-wall-v3, push-v3, reach-v3, box-close-v3, drawer-close-v3,
hammer-v3, pick-place-v3, push-wall-v3, reach-wall-v3, stick-push-v3). The
noise-floor section below is where to read how much float32 rounding alone
moves a result. Successes under the expert
agree in all 8 episodes on 48 tasks (push-back-v3 8 against 7,
stick-pull-v3 7 against 8), and under random actions on all 50.

<details>
<summary>Per task, both action sources</summary>

Gap = median (max) over the 8 episodes, at the given step; then the first
step at which an object is more than 1 mm and 1 cm away: median over episodes
(earliest).

| Task | Actions | Objects' gap, median (max), at step 1 | 10 | 50 | 100 | 500 | Object > 1 mm, first step: median (earliest) | > 1 cm | Successes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| assembly-v3 | expert | 2e-08 (2e-08) | 3e-08 (3e-08) | 3e-07 (3e-04) | 9e-07 (1e-04) | 8e-06 (2e-04) | never (never) | never (never) | 8 / 8 of 8 |
| assembly-v3 | random | 2e-08 (2e-08) | 3e-08 (3e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | 4e-08 (7e-01) | never (147) | never (251) | 0 / 0 of 8 |
| basketball-v3 | expert | 1e-04 (1e-04) | 1e-06 (1e-06) | 8e-07 (1e-05) | 1e-06 (1e-05) | 1e-05 (2e-04) | never (never) | never (never) | 8 / 8 of 8 |
| basketball-v3 | random | 1e-04 (1e-04) | 1e-06 (1e-06) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (6e-03) | never (490) | never (never) | 0 / 0 of 8 |
| bin-picking-v3 | expert | 2e-08 (6e-08) | 2e-08 (8e-08) | 2e-07 (1e-02) | 1e-04 (1e-03) | 2e-04 (7e-04) | never (51) | never (never) | 8 / 8 of 8 |
| bin-picking-v3 | random | 2e-08 (6e-08) | 2e-08 (8e-08) | 2e-08 (2e-07) | 3e-08 (2e-07) | 3e-08 (2e-07) | never (never) | never (never) | 0 / 0 of 8 |
| box-close-v3 | expert | 3e-08 (1e-07) | 1e-06 (6e-05) | 6e-05 (8e-04) | 5e-04 (4e-03) | 5e-04 (5e-03) | 131 (72) | never (never) | 6 / 6 of 8 |
| box-close-v3 | random | 3e-08 (1e-07) | 3e-08 (3e-06) | 2e-07 (1e-06) | 2e-07 (1e-06) | 4e-07 (2e-02) | never (211) | never (215) | 0 / 0 of 8 |
| button-press-topdown-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 9e-05 (6e-04) | 2e-04 (9e-03) | 74 (67) | never (never) | 8 / 8 of 8 |
| button-press-topdown-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| button-press-topdown-wall-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (4e-07) | 8e-05 (2e-04) | 8e-05 (1e-04) | 64 (61) | never (never) | 8 / 8 of 8 |
| button-press-topdown-wall-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| button-press-v3 | expert | 3e-08 (4e-08) | 2e-08 (3e-08) | 3e-08 (7e-05) | 4e-05 (6e-04) | 4e-05 (7e-04) | 64 (62) | never (never) | 8 / 8 of 8 |
| button-press-v3 | random | 3e-08 (4e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| button-press-wall-v3 | expert | 3e-08 (4e-08) | 2e-08 (3e-08) | 3e-08 (1e-07) | 6e-05 (4e-04) | 8e-04 (3e-03) | 114 (80) | never (455) | 8 / 8 of 8 |
| button-press-wall-v3 | random | 3e-08 (4e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| coffee-button-v3 | expert | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-07 (3e-06) | 2e-05 (7e-05) | 1e-04 (3e-04) | never (never) | never (never) | 8 / 8 of 8 |
| coffee-button-v3 | random | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | never (never) | never (never) | 0 / 0 of 8 |
| coffee-pull-v3 | expert | 5e-08 (7e-08) | 2e-06 (7e-06) | 9e-04 (1e-02) | 2e-03 (2e-02) | 2e-03 (2e-02) | 52 (49) | never (never) | 8 / 8 of 8 |
| coffee-pull-v3 | random | 5e-08 (7e-08) | 2e-06 (7e-06) | 1e-06 (1e-05) | 2e-06 (1e-05) | 4e-06 (1e-05) | never (never) | never (never) | 0 / 0 of 8 |
| coffee-push-v3 | expert | 4e-08 (8e-08) | 2e-07 (4e-06) | 2e-03 (1e-02) | 2e-03 (2e-02) | 8e-03 (6e-02) | never (48) | never (189) | 8 / 8 of 8 |
| coffee-push-v3 | random | 4e-08 (8e-08) | 1e-07 (4e-06) | 3e-06 (4e-06) | 2e-06 (4e-06) | 2e-06 (3e-06) | never (never) | never (never) | 0 / 0 of 8 |
| dial-turn-v3 | expert | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (9e-08) | 2e-06 (2e-03) | 6e-06 (1e-04) | never (81) | never (never) | 8 / 8 of 8 |
| dial-turn-v3 | random | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | never (never) | never (never) | 0 / 0 of 8 |
| disassemble-v3 | expert | 2e-08 (9e-08) | 2e-08 (3e-08) | 3e-08 (1e-06) | 7e-04 (1e-03) | 6e-04 (1e-03) | never (never) | never (never) | 7 / 7 of 8 |
| disassemble-v3 | random | 2e-08 (9e-08) | 2e-08 (3e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | 3e-08 (4e-08) | never (never) | never (never) | 0 / 0 of 8 |
| door-close-v3 | expert | 3e-07 (4e-07) | 3e-06 (4e-06) | 2e-06 (1e-03) | 5e-06 (4e-04) | 3e-05 (4e-04) | never (47) | never (never) | 8 / 8 of 8 |
| door-close-v3 | random | 3e-07 (4e-07) | 3e-06 (4e-06) | 5e-06 (7e-06) | 5e-06 (7e-06) | 5e-06 (7e-06) | never (never) | never (never) | 0 / 0 of 8 |
| door-lock-v3 | expert | 6e-08 (8e-08) | 6e-08 (8e-08) | 6e-08 (8e-08) | 4e-07 (5e-07) | 1e-03 (2e-02) | 454 (311) | never (454) | 8 / 8 of 8 |
| door-lock-v3 | random | 6e-08 (8e-08) | 6e-08 (8e-08) | 6e-08 (9e-05) | 7e-08 (6e-07) | 3e-07 (9e-04) | never (377) | never (never) | 0 / 0 of 8 |
| door-open-v3 | expert | 3e-08 (3e-08) | 3e-08 (3e-08) | 6e-05 (3e-03) | 3e-05 (7e-05) | 4e-05 (2e-04) | never (27) | never (never) | 8 / 8 of 8 |
| door-open-v3 | random | 3e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| door-unlock-v3 | expert | 6e-08 (8e-08) | 6e-08 (8e-08) | 3e-04 (7e-04) | 2e-06 (2e-05) | 6e-04 (3e-02) | 180 (52) | 420 (351) | 8 / 8 of 8 |
| door-unlock-v3 | random | 6e-08 (8e-08) | 6e-08 (8e-08) | 6e-08 (8e-08) | 2e-07 (5e-07) | 2e-07 (5e-06) | never (375) | never (never) | 0 / 0 of 8 |
| drawer-close-v3 | expert | 5e-08 (7e-08) | 6e-08 (2e-07) | 6e-08 (4e-07) | 3e-08 (5e-08) | 3e-08 (5e-08) | never (never) | never (never) | 8 / 8 of 8 |
| drawer-close-v3 | random | 6e-08 (8e-08) | 1e-07 (3e-07) | 5e-07 (9e-04) | 5e-07 (9e-04) | 6e-06 (2e-03) | never (114) | never (223) | 1 / 1 of 8 |
| drawer-open-v3 | expert | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 7e-08 (4e-07) | 5e-08 (9e-08) | never (never) | never (never) | 8 / 8 of 8 |
| drawer-open-v3 | random | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | never (never) | never (never) | 0 / 0 of 8 |
| faucet-close-v3 | expert | 2e-08 (4e-08) | 2e-08 (4e-08) | 4e-08 (8e-08) | 3e-08 (6e-08) | 7e-06 (7e-03) | 410 (151) | never (305) | 8 / 8 of 8 |
| faucet-close-v3 | random | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | never (never) | never (never) | 0 / 0 of 8 |
| faucet-open-v3 | expert | 2e-08 (4e-08) | 2e-08 (4e-08) | 1e-07 (2e-07) | 3e-08 (3e-07) | 4e-03 (1e-01) | 440 (219) | never (347) | 8 / 8 of 8 |
| faucet-open-v3 | random | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | 2e-08 (4e-08) | never (never) | never (never) | 0 / 0 of 8 |
| hammer-v3 | expert | 8e-08 (8e-08) | 4e-07 (5e-07) | 7e-06 (3e-05) | 3e-04 (1e-03) | 1e-03 (3e-03) | never (never) | never (never) | 8 / 8 of 8 |
| hammer-v3 | random | 8e-08 (8e-08) | 4e-07 (5e-07) | 4e-07 (4e-07) | 3e-07 (4e-07) | 9e-07 (8e-02) | never (125) | never (207) | 0 / 0 of 8 |
| hand-insert-v3 | expert | 2e-08 (3e-08) | 2e-08 (2e-04) | 2e-07 (5e-05) | 4e-06 (2e-05) | 2e-06 (3e-05) | never (never) | never (never) | 8 / 8 of 8 |
| hand-insert-v3 | random | 2e-08 (3e-08) | 2e-08 (2e-04) | 3e-08 (2e-05) | 3e-08 (2e-05) | 3e-08 (3e-04) | never (never) | never (never) | 0 / 0 of 8 |
| handle-press-side-v3 | expert | 2e-08 (4e-08) | 3e-08 (2e-06) | 1e-04 (1e-03) | 1e-04 (8e-04) | 4e-05 (1e-04) | never (41) | never (never) | 8 / 8 of 8 |
| handle-press-side-v3 | random | 2e-08 (4e-08) | 2e-08 (4e-08) | 4e-08 (3e-04) | 4e-08 (3e-04) | 1e-07 (5e-05) | never (130) | never (never) | 1 / 1 of 8 |
| handle-press-v3 | expert | 3e-08 (3e-06) | 2e-05 (1e-04) | 8e-07 (1e-04) | 3e-07 (3e-05) | 6e-08 (1e-07) | never (never) | never (never) | 8 / 8 of 8 |
| handle-press-v3 | random | 3e-08 (3e-06) | 1e-06 (7e-05) | 2e-05 (2e-03) | 3e-05 (2e-03) | 1e-04 (2e-03) | never (19) | never (never) | 0 / 0 of 8 |
| handle-pull-side-v3 | expert | 1e-08 (4e-08) | 2e-08 (4e-08) | 8e-08 (8e-07) | 1e-06 (3e-06) | 3e-06 (2e-05) | never (never) | never (never) | 8 / 8 of 8 |
| handle-pull-side-v3 | random | 1e-08 (4e-08) | 2e-08 (4e-08) | 1e-08 (4e-08) | 1e-08 (4e-08) | 5e-07 (4e-04) | never (never) | never (never) | 0 / 0 of 8 |
| handle-pull-v3 | expert | 1e-08 (4e-08) | 3e-08 (4e-08) | 1e-05 (5e-05) | 4e-06 (5e-05) | 3e-05 (1e-04) | never (never) | never (never) | 8 / 8 of 8 |
| handle-pull-v3 | random | 1e-08 (4e-08) | 3e-08 (4e-08) | 2e-08 (4e-08) | 1e-08 (4e-08) | 5e-07 (2e-04) | never (never) | never (never) | 0 / 0 of 8 |
| lever-pull-v3 | expert | 9e-08 (1e-07) | 4e-08 (7e-08) | 2e-06 (7e-06) | 3e-07 (6e-06) | 8e-05 (6e-03) | 343 (161) | never (272) | 8 / 8 of 8 |
| lever-pull-v3 | random | 9e-08 (1e-07) | 4e-08 (7e-08) | 8e-08 (1e-07) | 7e-08 (7e-08) | 9e-08 (1e-07) | never (never) | never (never) | 0 / 0 of 8 |
| peg-insert-side-v3 | expert | 1e-08 (2e-08) | 1e-08 (2e-08) | 2e-08 (2e-07) | 8e-06 (2e-04) | 3e-04 (1e-03) | never (87) | never (never) | 8 / 8 of 8 |
| peg-insert-side-v3 | random | 1e-08 (2e-08) | 1e-08 (2e-08) | 1e-08 (2e-08) | 2e-08 (2e-08) | 3e-07 (4e-06) | never (never) | never (never) | 0 / 0 of 8 |
| peg-unplug-side-v3 | expert | 1e-05 (3e-05) | 1e-06 (1e-05) | 2e-04 (5e-04) | 1e-03 (2e-02) | 2e-03 (5e-02) | never (76) | never (119) | 8 / 8 of 8 |
| peg-unplug-side-v3 | random | 1e-05 (3e-05) | 1e-06 (4e-06) | 2e-05 (2e-05) | 3e-05 (6e-05) | 2e-04 (3e-04) | never (never) | never (never) | 0 / 0 of 8 |
| pick-out-of-hole-v3 | expert | 1e-07 (1e-07) | 1e-07 (1e-07) | 1e-07 (1e-07) | 4e-05 (1e-04) | 1e-04 (6e-04) | never (never) | never (never) | 8 / 8 of 8 |
| pick-out-of-hole-v3 | random | 1e-07 (1e-07) | 1e-07 (1e-07) | 1e-07 (1e-07) | 1e-07 (1e-07) | 1e-07 (1e-07) | never (never) | never (never) | 0 / 0 of 8 |
| pick-place-v3 | expert | 1e-06 (5e-06) | 2e-06 (6e-06) | 3e-04 (8e-04) | 3e-04 (7e-04) | 4e-04 (1e-03) | never (never) | never (never) | 8 / 8 of 8 |
| pick-place-v3 | random | 1e-06 (5e-06) | 1e-06 (6e-06) | 1e-06 (6e-06) | 1e-06 (4e-06) | 7e-06 (2e-01) | never (174) | never (227) | 0 / 0 of 8 |
| pick-place-wall-v3 | expert | 5e-08 (2e-06) | 1e-07 (1e-06) | 3e-04 (1e-03) | 2e-04 (8e-04) | 1e-03 (2e-03) | never (315) | never (never) | 8 / 8 of 8 |
| pick-place-wall-v3 | random | 5e-08 (2e-06) | 1e-07 (1e-06) | 2e-06 (1e-05) | 4e-06 (8e-06) | 8e-06 (8e-01) | never (178) | never (307) | 0 / 0 of 8 |
| plate-slide-back-side-v3 | expert | 2e-08 (2e-08) | 2e-08 (2e-08) | 4e-07 (5e-07) | 2e-07 (5e-07) | 1e-07 (3e-05) | never (227) | never (never) | 8 / 8 of 8 |
| plate-slide-back-side-v3 | random | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-07) | never (never) | never (never) | 0 / 0 of 8 |
| plate-slide-back-v3 | expert | 3e-10 (3e-10) | 3e-10 (3e-10) | 3e-07 (4e-07) | 6e-07 (7e-07) | 2e-06 (4e-06) | never (never) | never (never) | 8 / 8 of 8 |
| plate-slide-back-v3 | random | 3e-10 (3e-10) | 3e-10 (3e-10) | 3e-10 (3e-10) | 3e-10 (3e-10) | 3e-10 (9e-07) | never (never) | never (never) | 0 / 0 of 8 |
| plate-slide-side-v3 | expert | 2e-08 (2e-08) | 2e-08 (2e-08) | 1e-06 (2e-04) | 4e-06 (8e-05) | 2e-06 (7e-06) | never (never) | never (never) | 8 / 8 of 8 |
| plate-slide-side-v3 | random | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (3e-07) | never (never) | never (never) | 0 / 0 of 8 |
| plate-slide-v3 | expert | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-07 (4e-07) | 3e-07 (4e-07) | 3e-07 (5e-07) | never (never) | never (never) | 8 / 8 of 8 |
| plate-slide-v3 | random | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-08) | 2e-08 (2e-06) | never (never) | never (never) | 0 / 0 of 8 |
| push-back-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-07 (7e-07) | 4e-06 (4e-01) | never (311) | never (314) | 8 / 7 of 8 |
| push-back-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| push-v3 | expert | 6e-08 (1e-06) | 2e-07 (4e-06) | 4e-04 (5e-03) | 3e-04 (5e-03) | 8e-04 (5e-03) | never (46) | never (never) | 8 / 8 of 8 |
| push-v3 | random | 6e-08 (1e-06) | 2e-07 (5e-06) | 2e-06 (7e-06) | 2e-06 (5e-06) | 8e-06 (3e-01) | never (152) | never (230) | 0 / 0 of 8 |
| push-wall-v3 | expert | 5e-08 (4e-07) | 4e-07 (2e-05) | 1e-03 (6e-03) | 1e-03 (4e-03) | 1e-03 (3e-03) | never (39) | never (never) | 8 / 8 of 8 |
| push-wall-v3 | random | 6e-08 (4e-07) | 7e-07 (2e-05) | 3e-06 (6e-06) | 3e-06 (7e-06) | 1e-05 (9e-01) | never (182) | never (213) | 0 / 0 of 8 |
| reach-v3 | expert | 1e-06 (5e-06) | 2e-06 (6e-06) | 2e-06 (4e-06) | 2e-06 (4e-06) | 7e-06 (2e-05) | never (never) | never (never) | 8 / 8 of 8 |
| reach-v3 | random | 1e-06 (5e-06) | 1e-06 (6e-06) | 1e-06 (6e-06) | 2e-06 (7e-06) | 7e-06 (1e+00) | never (146) | never (189) | 0 / 0 of 8 |
| reach-wall-v3 | expert | 1e-06 (1e-04) | 2e-06 (6e-06) | 1e-06 (1e-05) | 4e-06 (5e-06) | 5e-06 (2e-05) | never (never) | never (never) | 8 / 8 of 8 |
| reach-wall-v3 | random | 1e-06 (1e-04) | 2e-06 (1e-05) | 2e-06 (9e-06) | 4e-06 (5e-06) | 6e-06 (3e-01) | never (271) | never (409) | 0 / 0 of 8 |
| shelf-place-v3 | expert | 1e-08 (3e-08) | 1e-08 (3e-08) | 3e-07 (5e-07) | 6e-07 (2e-06) | 6e-05 (9e-02) | 168 (124) | never (200) | 8 / 8 of 8 |
| shelf-place-v3 | random | 1e-08 (3e-08) | 1e-08 (3e-08) | 1e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (2e-06) | never (never) | never (never) | 0 / 0 of 8 |
| soccer-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-05 (9e-05) | 5e-05 (1e-02) | 9e-05 (2e+00) | never (109) | never (156) | 7 / 7 of 8 |
| soccer-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (5e-04) | never (never) | never (never) | 0 / 0 of 8 |
| stick-pull-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 3e-07 (4e-06) | 8e-04 (1e-03) | 5e-03 (1e-01) | 142 (82) | never (88) | 7 / 8 of 8 |
| stick-pull-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 3e-08 (3e-08) | 6e-08 (3e-04) | 3e-07 (1e+00) | never (197) | never (never) | 0 / 0 of 8 |
| stick-push-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 3e-07 (6e-07) | 3e-05 (3e-04) | 4e-05 (1e-04) | never (never) | never (never) | 8 / 8 of 8 |
| stick-push-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 3e-08 (3e-08) | 6e-08 (2e-06) | 3e-07 (7e-01) | never (182) | never (211) | 1 / 1 of 8 |
| sweep-into-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 7e-07 (4e-04) | 1e-05 (4e-03) | 8e-06 (4e-03) | never (54) | never (never) | 6 / 6 of 8 |
| sweep-into-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (3e-08) | 3e-08 (2e-03) | never (233) | never (never) | 0 / 0 of 8 |
| sweep-v3 | expert | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-07 (3e-07) | 5e-06 (4e-05) | 1e-05 (4e-05) | never (never) | never (never) | 8 / 8 of 8 |
| sweep-v3 | random | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | 2e-08 (3e-08) | never (never) | never (never) | 0 / 0 of 8 |
| window-close-v3 | expert | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 6e-08 (4e-05) | never (239) | never (never) | 8 / 8 of 8 |
| window-close-v3 | random | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | 3e-08 (5e-08) | never (never) | never (never) | 0 / 0 of 8 |
| window-open-v3 | expert | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | 2e-08 (5e-08) | 3e-08 (4e-07) | never (never) | never (never) | 8 / 8 of 8 |
| window-open-v3 | random | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | 1e-08 (5e-08) | never (never) | never (never) | 0 / 0 of 8 |

</details>

## Contact pairs and contact room

**Pairs.** `tools/contact_pairs.py`, `docs/data/contact-pairs-gpu-973aff4.jsonl`.
Along Meta-World's expert (4 episodes a task, every 5th step: 400 states a
task), each state's configuration is given to C MuJoCo (Meta-World's model)
and to MuJoCo Warp (through metaworld-mjx), and the contacts are compared geom
pair by geom pair. 502 pairs touch on either side. Across them (pair-states):

| | `72d5221` (earlier GPU run, before the multi-point and GJK fixes) | `973aff4` |
|---|---:|---:|
| Pair-states touching in C / in Warp | 65,287 / 64,103 | 76,234 / 74,884 |
| Touching in C only | 2,401 | 1,370 |
| Touching in Warp only | 1,217 | 20 |
| Largest gap in the deepest point's depth, m | 3.3e-2 | 8.7e-7 |

Of the 1,370 states where only C has a contact, 1,302 are the button and
its box in the three button-press tasks (button-press-v3,
button-press-topdown-v3, button-press-topdown-wall-v3: box geoms 41 and 42
against the button's cylinder, 170 to 264 of 400 states each, Warp 0).
The cause is not found. Those tasks' returns are equivalent
(-0.4%, +0.7%, -0.1%) and their success rates 256 of 256 on both sides. Of the remaining 68: sweep-into-v3's
table and puck 51, peg-unplug-side-v3 11, basketball-v3 4, reach-wall-v3 1
and button-press-wall-v3 1. Warp-only: button-press-wall-v3 18 (the same
button pair, the other way round), peg-unplug-side-v3 1 and assembly-v3 1.
The largest angle between the two sides' mean contact normals is 89.8
degrees on one pair (button-press-wall-v3, the left claw and the button's
geom 47); the next are 22.5, 19.7 and 16.0 degrees. On 45 of the 502
pairs the mean point count differs by more than 0.1 (box-close-v3's lid
and box: 2.0 in C, 4.0 in Warp).

**Room.** `tools/warp_room.py`, `docs/data/warp-room-gpu-973aff4.jsonl`. MuJoCo
Warp gives all environments stepped at once one buffer of `naconmax`
contact slots, and each environment `njmax` constraint rows; what does not fit
is dropped, so the port raises instead (d7b8877). 8 worlds, the expert for 500
steps, 50 tasks: the most contacts one world held is 61 (button-press-v3 and
button-press-topdown-v3), then 52 (peg-insert-side-v3), 47 and 45; the most
constraint rows 228 (button-press-topdown-v3); the most in one batch of 8
443 contacts. `VectorEnv` sizes 96 slots a lane, 1.5 times the most a world
held when it was measured (63 on the CPU).

## Stage by stage

`tools/stage_diff.py`. From the same MuJoCo state, each side runs one
physics step in stages (kinematics, collision, constraint, velocity,
acceleration, solver, integration) and each stage's outputs are compared; a
stage "departs" when a quantity is beyond a tolerance set from float32
rounding (perturbation 9.5e-7, relative 1e-5, contact normals 1e-4). 
"Isolated" runs each
of Warp's stages from C's inputs, so a departure belongs to that stage.
"Chained" runs Warp's own pipeline, so earlier departures carry forward. A
state counts once per stage. A third comparison, same-model, gave the chained
counts again. The sweeps: 50 tasks, 300 states each, CPU
(`stage-diff-cpu-0937cce.jsonl`, before the weld patch;
`stage-diff-cpu-0603b81.jsonl`, with it), and 11 tasks with past gaps, 300
states each, on the GPU at `973aff4` (`stage-diff-gpu-973aff4.jsonl`).

| Stage, states departing | CPU 50 tasks, `0937cce` (15,000 states), isolated | CPU 50 tasks, `0603b81`, isolated | GPU 11 tasks, `973aff4` (3,300 states), isolated | GPU 11 tasks, chained |
|---|---:|---:|---:|---:|
| Kinematics | 600 | 600 | 0 | 0 |
| Collision | 3,845 | 3,845 | 648 | 639 |
| Constraint | 10,607 | 10,607 | 2,125 | 2,352 |
| Velocity (the weld rows' reference acceleration) | 4,308 | 17 | 2 | 661 |
| Acceleration | 0 | 0 | 0 | 13 |
| Solver | 3 | 3 | 1 | 202 |
| Integration | 1 | 1 | 0 | 513 |

- **Weld.** Before the patch, Warp's weld rows (the hand's mocap constraint)
  departed from C's in 4,308 of 15,000 states, all 50 tasks; after it, 17
  (hammer-v3 2 and soccer-v3 1 on a weld row's `efc.aref`, the largest gap
  5.8e-4; stick-pull-v3 14 on a contact row's velocity). Chained, the solver stage departed in 2,130 states before and
  1,097 after.
- **Kinematics, 600 states**: basketball-v3 and sweep-v3 (all 300 states
  of each), the goal site's `site_xpos`. These goal sites are compiled in their
  body's frame, and a2355fd keeps the compiled offset at reset as C does. The
  CPU sweeps ran before that commit; the GPU run did not include these tasks.
- **Constraint, `efc.pos`**: 2,125 of the GPU's 3,300 states, and most of
  the CPU's 10,607, depart on `efc.pos` of friction rows. The lead's notes from
  the CPU sweep attribute this to bookkeeping (Warp writes the 1 mm gripper
  margin into the row's position where C writes 0; `efc.aref` and `efc.D`
  agree). It was not re-verified on the GPU rows, and it hides later stages in
  the chained mode. **Not resolved here.**
- **Collision** on the GPU: 648 states, by quantity contact count (409),
  normal (171) and position (68); per-quantity counts are lower bounds.
  Contact by contact, see the pairs section.

## Model diff

`tools/model_diff.py`, `docs/data/model-diff-973aff4.jsonl`. For each of the
50 tasks, Meta-World's compiled model against the port's, field by field,
loaded and after 3 resets (episode-start and derived values), 350 comparisons.
**No undocumented difference**: the only differing fields are

- `opt.iterations`, `opt.ls_iterations`: 6 and 6 against 50 and 50 on the
  default solver setting (`SawyerXYZConfig(solver_iterations=50,
  ls_iterations=50)` is Meta-World's);
- `opt.disableflags`: the port sets native CCD off and islands off (see
  differences.md);
- `body_pos` after reset (33 tasks): bodies the reset places; compared by the
  reset gap, below;
- `site_pos` on 6 tasks (basketball-v3, door-lock-v3, door-unlock-v3,
  faucet-close-v3, faucet-open-v3, sweep-v3): the goal markers and same-frame
  sites that nothing reads (differences.md, "Rendering only").

676 fields were compared; the rest match, geom margins included. The
largest reset gap of a model field is 6.6e-8.

## Task code, traced

`tools/task_trace.py`, `docs/data/task-trace-4f1ffd2.jsonl`. The physics is
the input boundary: C MuJoCo computes each state's kinematics, contacts and
constraint forces, and both sides' task code (Meta-World's `evaluate_state`
and observation, the port's `_get_obs` and `compute_reward`, in float64) reads
the same arrays. From each of Meta-World's expert states, segments in joint
space are sampled; every jump of a flag (success, near_object, grasp_success)
or of the reward is located by bisection on each side and the two locations
compared, and both sides are compared 3 micrometres either side of each edge.
At `4f1ffd2`: 50 tasks, 219,517 states, 12,920 jumps on Meta-World's side,
**0 unmatched** on the port's, none dropped (bracket cap 16,384). Largest
gaps over the tasks: observation 3.0e-8, reward 1.8e-6 (dial-turn-v3),
success 0; the tool recorded 0 disagreements. Reset draws (2,000 a task): the
port's bounds are Meta-World's to 1.2e-7, the smallest Kolmogorov-Smirnov p
over the tasks is 0.013, and none of the port's draws is one Meta-World's
rejection loop would redraw. (Before 5664c1d, 29 of 100,000 sweep-into-v3
draws were refused by Meta-World.)

What this does not cover: a comparison that occurs on one side only. On 15
tasks one side has a comparison, with a line the other never reaches in the
probed states (for example `reward.py:64` on door-close-v3, which Meta-World's
expert states never trigger). "Not detected" means no jump differs where
both sides cross; it does not prove those lines identical. Constants such as
`hand_init_pos` and the mocap bounds are covered only through reset bounds
and the goal space.

## Resets

**One reset, first observation.** The "Reset" row of the one-step table above:
given Meta-World's reset vector, the first observation agrees to a median
(over tasks) of 2.0e-7 on the GPU at `973aff4`, except disassemble-v3 (0.56,
below). Over 64 draws (`docs/data/reset-gaps-efdd3d9-0e87353.jsonl`, CPU,
before the weld fix), the largest gaps per task were 2.2e-4 for 41 tasks
(the hand's settle, closed by the weld fix), handle-press-v3 and
handle-pull-v3 6.8e-4, door-lock-v3 5.8e-4, door-unlock-v3 3.8e-4,
box-close-v3 4.5e-3, disassemble-v3 0.92. The earlier claim that the first
observation is within 1.8e-3 does not hold over 64 draws.

**Reset sequence.** `tools/reset_sequence.py` runs Meta-World's reset (a
`reset_model`, `mj_resetData`, then a second `reset_model`) against a single
`reset_model`, in C, 50 tasks, 64 draws, seed 0. 35 tasks are bitwise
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
episodes, 239 of 256 against Meta-World's 241 (`default` solver).

**Left open**: the arm is not settled at reset on every task (Meta-World's wrist
moves up to 1.7 rad/s; before the weld fix the port's joints were 4.2e-3 rad
and 3.9e-2 rad/s off, the hand within 1.5e-4; not remeasured since); `qacc_warmstart`, `ctrl`
and `act` are kept by the port's second reset where `mj_resetData` zeroes
them.

**Door reset.** `docs/data/door-reset-dea1568-f5aadae.jsonl`: door-lock and
door-unlock settle the hand with the door placed; the first observation's gap
fell from 7.6e-3 to 1.3e-3 and `init_tcp`'s from 1.0e-2 to 1.4e-3 (16 draws).

## Islands

`tools/islands.py`, `docs/data/islands-push-v3.jsonl`. Warp solves the whole
scene at once rather than per island (`mjDSBL_ISLAND`). Meta-World's expert on
push-v3 in C MuJoCo, 64 episodes, with and without the flag: mean return 4434.2
on both, 64 of 64 successes on both, median 59.5 steps on both, and 62 of 64
episodes bit-identical. Run on a CPU Mac at commit `a2355fd`; push-v3 only.

## Meta-World's own spread between MuJoCo releases

Meta-World 3.1.2 pins MuJoCo 3.3.0 on Python below 3.14 and allows any 3.x on
3.14. We check against it on 3.10, the release the port's engine is. How far
does Meta-World's own expert move between the two?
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

So on these tasks "Meta-World's return" depends on its MuJoCo release by tens
of percent. We use 3.10 because it is the port's engine release and the one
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
`5fc93d8` on bob, 256 episodes, `default` solver:

- `tools/same_policy.py --paired` (`docs/data/same-policy-paired-gpu-5fc93d8.jsonl`):
  metaworld-mjx resets from Meta-World's own frozen reset vectors, episode
  for episode, and each episode's return is differenced with Meta-World's.
- `tools/fp_floor.py` (`docs/data/fp-floor-5fc93d8.jsonl`): Meta-World
  against itself, on the same vectors, with its state after each reset
  (joint positions and velocities, the mocap pose) rounded to float32. This
  is the floor any float32 port starts from. It rounds only once per
  episode, so for chaotic tasks it is a lower bound of what float32
  arithmetic at every step does.

| | metaworld-mjx against Meta-World | Meta-World float32 reset against Meta-World |
|---|---:|---:|
| Success equivalent within ±5 points | 50 | 50 |
| Episodes whose success differs, all tasks (of 12,800) | 27 | 0 |
| Return equivalent within ±5% | 46 | 48 |
| Return, no difference found | 2 (coffee-push, sweep-into) | 2 (coffee-push, stick-pull) |
| Return, different | 2 (push-back, stick-pull) | 0 |

Paired, the unpaired "different" verdicts change: push-back-v3 is +0.5% to
+6.8% (it was -10.4% unpaired: most of that was the spread between reset
vectors), stick-pull-v3 -13.6% to -0.6%, window-open-v3 -0.0% to +0.1%.

The episodes whose success differs: disassemble-v3 6 gained and 10 lost,
box-close-v3 4 and 2, peg-unplug-side-v3 0 and 2, stick-pull-v3 1 and 1,
basketball-v3 1 and 0.

Most tasks are chaotic only in a few episodes: the median per-episode
return gap is below 1e-3 on 38 tasks. Where it is not, the floor tells
chaos from a systematic difference:

| Task | Median per-episode return gap, port | Episodes within 1% of Meta-World's return, port | Same, float32 floor |
|---|---:|---:|---:|
| door-unlock-v3 | 4.8e-2 | 29 | 250 |
| stick-pull-v3 | 3.0e-2 | 58 | 141 |
| box-close-v3 | 1.0e-2 | 120 | 252 |
| coffee-push-v3 | 6.6e-3 | 105 | 184 |
| peg-unplug-side-v3 | 4.2e-3 | 166 | 184 |
| button-press-v3 | 3.7e-3 | 227 | 239 |
| button-press-wall-v3 | 3.6e-3 | 237 | 232 |
| disassemble-v3 | 2.9e-3 | 169 | 256 |

stick-pull, coffee-push, peg-unplug-side and button-press-wall are chaotic
in Meta-World itself: rounding the start to float32 already moves a third
to half of their episodes by over 1%. door-unlock-v3 is not: nearly every
episode differs by about 5% while its mean stays within 1 to 3%, a
systematic difference (its one-step hand gap, 1.7e-3 m, is also the
largest of the 50 tasks). Open, with box-close-v3 and disassemble-v3. The
button-press tasks' gap is the button housing's contacts (contact pairs
above).

## Run to run on a GPU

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

Timed on bob in windows the owner approved (labd plans
`2026-12-15-mwmjx-speed-4`, `-5`, `-6`), at `973aff4`:
metaworld-mjx alone on a locked NVIDIA L40S with 6 locked host cores,
Meta-World 3.1.2 on locked CPU cores (an L3 group of 6 cores each, SMT
siblings idle). Raw rows: `docs/data/speed-gpu-973aff4.jsonl`,
`speed-cpu-973aff4.jsonl`, `patch-cost-gpu-973aff4.jsonl`,
`train-cost-973aff4.jsonl` (`tools/speed.py`, `tools/train_cost.py`). Each
rate is the median of 3 repeats of 1,000 steps after compiling and warming
up, the expert's goals drawn as MT1's.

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
anything measurable (53,278 to 53,997 steps/s).

**SAC's training cost** (Ajax's SAC with its defaults, 1 env, seed 1, 2
chunks of 50,000 steps, no evaluation; door-close-v3 and
handle-press-side-v3): Meta-World 0.19 to 0.24 h per 100,000 steps, using
4.0 to 4.3 cores (measured: the run's thread settings did not hold it to
one); metaworld-mjx 0.12 to 0.15 h per 100,000 steps on the L40S, using 1.1
host cores. With one environment SAC is bound by the agent, not the physics,
on both sides.

## Not checked yet

- Learning: an agent trained from scratch on both sides, as gymnasium-mjx
  does with SAC. The tools are in `tools/curves*.py`; no result is in the
  repository. The expert checks show the tasks can be solved alike, not that
  they are learned alike.
- The MT and ML benchmarks' goals and task lists are checked (test suite); a
  learning comparison on them is not.
- Long open-loop drift beyond 500 steps; more than 8 episodes of drift.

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
  `override-dependencies` (`mujoco==3.10.*`) even into another venv, so a venv
  meant for MuJoCo 3.3.0 gets 3.10. Build it outside the project with
  `--no-config` and assert `mujoco.__version__`.

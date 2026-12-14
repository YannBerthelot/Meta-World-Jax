# How it is checked

Meta-World 3.0.0, on MuJoCo's C library (MuJoCo 3.10, float64), is the
reference. metaworld-mjx runs on MuJoCo Warp, float32. Every number below
comes from a tool in `tools/` (raw rows in `docs/data/`, tables from
`tools/report.py`) or a test in `tests/`.

**Where these ran.** On a CPU only: two cores, MuJoCo Warp's CPU backend,
JAX 0.12, warp-lang 1.13, MuJoCo 3.10. The sample sizes are set by that:
64 episodes a side, 20 states a task. They are meant to be rerun larger on a
GPU before a release.

## In the test suite

- **Model files** (`tests/test_assets.py`): every file under `assets/` has
  the same SHA-256 as Meta-World 3.0.0's.
- **Names** (`tests/test_names.py`): every geom, site, body and joint a task
  looks up exists in its model (a missing name reads index -1, silently).
- **Reward helpers** (`tests/test_reward_utils.py`): `tolerance` (all eight
  sigmoids), `hamacher_product` and `rect_prism_tolerance` give Meta-World's
  values to 1e-12 on random inputs, in float64.
- **Quaternions** (`tests/test_quaternions.py`): matrix to quaternion gives
  SciPy's (as Meta-World observes), sign included, to 2e-6.
- **One step** (`tests/test_one_step.py`): for assembly, pick-place and
  peg-insert-side, from Meta-World's states, the observation within 2e-2 and
  the success flag exact.

## One step from Meta-World's states, all 50 tasks

`tools/one_step.py`. Meta-World's scripted expert runs fully observable from
a frozen reset vector (drawn and frozen as Meta-World's benchmarks do). Every
20 steps of the first 200, in 2 episodes a task, its state (joint positions
and velocities, the mocap target, the solver's warm start, the previous
observation) is copied into metaworld-mjx, after metaworld-mjx's reset from
the same vector, and both take the expert's action once. Many of these states
have contacts: grasps, pushes, insertions.

Over the 1,000 states of the 50 tasks:

- **Success flag**: agrees in 990 (99.0%). Of the 10, 8 are stick-push-v3
  (its success needs a contact test, open in differences.md), 1 door-open-v3
  and 1 plate-slide-side-v3, both on the threshold.
- **Observation**: hand within 1.1e-2 (median over tasks of the median gap
  2e-5), gripper opening within 1e-2, objects within 1.4e-2 (median 1e-4).
- **Reset**: given Meta-World's reset vector, the first observation within
  1.8e-3.
- **Reward**: median gap 5e-5 (median over tasks). The largest gaps are
  single states where a small physical difference crosses one of a reward's
  thresholds (hammer-v3, pick-out-of-hole-v3, plate-slide-back-side-v3: up to
  7.4 in one state, medians below 2e-3).

Rows produced before the last two fixes (object quaternions, the stick's
orientation) were rerun after them: plate-slide-back-side, soccer,
stick-pull and stick-push.

<details>
<summary>Per task</summary>

Gaps are the largest over the task's states (observation: per part; reward:
largest and median); the last column counts success-flag disagreements.

| Task | States | Reset gap | Hand | Gripper | Objects | Reward gap max | median | Success disagrees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| assembly-v3 | 20 | 1e-04 | 7e-05 | 3e-03 | 3e-03 | 0.13 | 2e-05 | 0/20 |
| basketball-v3 | 20 | 1e-04 | 2e-04 | 1e-03 | 7e-04 | 0.0016 | 2e-06 | 0/20 |
| bin-picking-v3 | 20 | 1e-04 | 7e-05 | 2e-03 | 7e-03 | 2.7 | 1e-06 | 0/20 |
| box-close-v3 | 20 | 2e-03 | 2e-03 | 1e-04 | 2e-03 | 0.077 | 0.007 | 0/20 |
| button-press-topdown-v3 | 20 | 2e-04 | 6e-03 | 1e-03 | 5e-03 | 0.3 | 0.03 | 0/20 |
| button-press-topdown-wall-v3 | 20 | 2e-04 | 3e-03 | 0e+00 | 2e-03 | 0 | 0 | 0/20 |
| button-press-v3 | 20 | 2e-04 | 2e-03 | 2e-03 | 6e-04 | 0.013 | 0.002 | 0/20 |
| button-press-wall-v3 | 20 | 2e-04 | 1e-03 | 4e-06 | 2e-03 | 0.24 | 0.08 | 0/20 |
| coffee-button-v3 | 20 | 2e-04 | 8e-04 | 1e-04 | 3e-04 | 0.0025 | 0.001 | 0/20 |
| coffee-pull-v3 | 20 | 2e-04 | 9e-04 | 5e-03 | 6e-03 | 0.017 | 2e-06 | 0/20 |
| coffee-push-v3 | 20 | 2e-04 | 5e-04 | 3e-03 | 1e-02 | 0.00069 | 0 | 0/20 |
| dial-turn-v3 | 20 | 2e-04 | 3e-03 | 3e-05 | 1e-03 | 0.26 | 0.0005 | 0/20 |
| disassemble-v3 | 20 | 2e-03 | 3e-04 | 2e-03 | 7e-03 | 0.15 | 1e-05 | 0/20 |
| door-close-v3 | 20 | 2e-04 | 3e-05 | 9e-07 | 8e-05 | 0.00015 | 0 | 0/20 |
| door-lock-v3 | 20 | 2e-04 | 3e-03 | 0e+00 | 2e-03 | 0.26 | 4e-06 | 0/20 |
| door-open-v3 | 20 | 1e-04 | 7e-04 | 1e-04 | 4e-04 | 0.0032 | 0 | 1/20 |
| door-unlock-v3 | 20 | 1e-04 | 5e-04 | 9e-07 | 9e-06 | 0.0012 | 0.0002 | 0/20 |
| drawer-close-v3 | 20 | 1e-04 | 7e-04 | 3e-05 | 5e-04 | 0.0074 | 0 | 0/20 |
| drawer-open-v3 | 20 | 2e-04 | 3e-04 | 0e+00 | 2e-04 | 0.031 | 0.01 | 0/20 |
| faucet-close-v3 | 20 | 2e-04 | 2e-03 | 2e-03 | 2e-03 | 0.04 | 0 | 0/20 |
| faucet-open-v3 | 20 | 2e-04 | 6e-03 | 4e-03 | 4e-03 | 0.18 | 0 | 0/20 |
| hammer-v3 | 20 | 2e-04 | 2e-04 | 3e-03 | 2e-03 | 5.5 | 0.001 | 0/20 |
| hand-insert-v3 | 20 | 1e-04 | 5e-04 | 1e-03 | 4e-04 | 0.013 | 0 | 0/20 |
| handle-press-side-v3 | 20 | 1e-04 | 3e-04 | 9e-07 | 6e-04 | 0.034 | 0.002 | 0/20 |
| handle-press-v3 | 20 | 4e-04 | 5e-04 | 0e+00 | 5e-04 | 0.045 | 0.003 | 0/20 |
| handle-pull-side-v3 | 20 | 1e-04 | 2e-04 | 1e-03 | 2e-06 | 0.0021 | 0.0008 | 0/20 |
| handle-pull-v3 | 20 | 4e-04 | 4e-04 | 2e-05 | 2e-05 | 0.22 | 2e-05 | 0/20 |
| lever-pull-v3 | 20 | 2e-04 | 2e-04 | 8e-06 | 4e-04 | 0.0063 | 0.0005 | 0/20 |
| peg-insert-side-v3 | 20 | 1e-04 | 1e-03 | 6e-04 | 1e-03 | 0.0027 | 3e-06 | 0/20 |
| peg-unplug-side-v3 | 20 | 1e-04 | 1e-03 | 4e-04 | 4e-03 | 0.23 | 0.0003 | 0/20 |
| pick-out-of-hole-v3 | 20 | 1e-04 | 7e-05 | 6e-04 | 4e-04 | 5.7 | 0.0009 | 0/20 |
| pick-place-v3 | 20 | 1e-04 | 2e-04 | 6e-03 | 8e-03 | 0.0018 | 0 | 0/20 |
| pick-place-wall-v3 | 20 | 1e-04 | 3e-04 | 6e-03 | 5e-03 | 0.0027 | 8e-05 | 0/20 |
| plate-slide-back-side-v3 | 20 | 1e-04 | 1e-03 | 7e-06 | 1e-02 | 7.4 | 0.0002 | 0/20 |
| plate-slide-back-v3 | 20 | 1e-04 | 1e-02 | 1e-02 | 8e-03 | 2.2 | 0.01 | 0/20 |
| plate-slide-side-v3 | 20 | 1e-04 | 5e-03 | 3e-06 | 5e-03 | 0.22 | 0.0002 | 1/20 |
| plate-slide-v3 | 20 | 1e-04 | 3e-04 | 0e+00 | 8e-05 | 0.0029 | 0 | 0/20 |
| push-back-v3 | 20 | 1e-04 | 1e-03 | 6e-03 | 6e-04 | 0.0091 | 1e-05 | 0/20 |
| push-v3 | 20 | 1e-04 | 9e-05 | 4e-03 | 4e-03 | 0.014 | 0 | 0/20 |
| push-wall-v3 | 20 | 1e-04 | 6e-04 | 8e-03 | 5e-03 | 0.015 | 0 | 0/20 |
| reach-v3 | 20 | 1e-04 | 4e-05 | 1e-06 | 5e-04 | 0.0016 | 0 | 0/20 |
| reach-wall-v3 | 20 | 6e-04 | 3e-05 | 9e-07 | 7e-04 | 0.00072 | 0 | 0/20 |
| shelf-place-v3 | 20 | 1e-04 | 2e-04 | 1e-03 | 7e-04 | 0.0067 | 0.0006 | 0/20 |
| soccer-v3 | 20 | 1e-04 | 9e-05 | 2e-05 | 3e-03 | 0.017 | 0.0002 | 0/20 |
| stick-pull-v3 | 20 | 1e-04 | 1e-03 | 2e-03 | 7e-03 | 0.0041 | 0.0002 | 0/20 |
| stick-push-v3 | 20 | 1e-04 | 1e-03 | 2e-03 | 7e-03 | 0.00068 | 9e-06 | 8/20 |
| sweep-into-v3 | 20 | 1e-04 | 3e-03 | 3e-03 | 3e-03 | 0.041 | 0.001 | 0/20 |
| sweep-v3 | 20 | 1e-04 | 5e-05 | 3e-03 | 8e-03 | 0.0022 | 3e-06 | 0/20 |
| window-close-v3 | 20 | 2e-04 | 1e-03 | 1e-06 | 5e-06 | 0.0025 | 0.0002 | 0/20 |
| window-open-v3 | 20 | 2e-04 | 8e-04 | 2e-05 | 3e-06 | 0.013 | 0.0002 | 0/20 |


</details>

## Meta-World's scripted expert on both sides

`tools/same_policy.py`. The same deterministic expert (`metaworld.policies`)
runs 64 episodes of 500 steps on each side, fully observable, from each
side's own reset draws (Meta-World's drawn and frozen as its benchmarks do).
Reported: the success rate (success at any step, as Meta-World counts it),
with a 90% Newcombe interval of the difference (equivalent when inside
±10 points; not shown when the interval is too wide to tell), the median
steps to first success and the mean return.

Two solver settings: `default` is `make()`'s (6 Newton iterations, 6 line
search), `metaworld` is Meta-World's (50 and 50). On the 8 tasks run with
both, they give the same success counts and steps to success, and returns
within 0.5%.

| Task | Solver | Success, Meta-World | Success, metaworld-mjx | Difference, 90% CI | Verdict | Steps to success (median) | Return (mean) |
|---|---|---:|---:|---|---|---|---|
| reach-v3 | default | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 46.0 / 47.0 | 4842 / 4839 (-0%) |
| reach-v3 | metaworld | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 46.0 / 47.0 | 4842 / 4839 (-0%) |
| push-v3 | default | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 60.5 / 61.0 | 4435 / 3950 (-11%) |
| push-v3 | metaworld | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 60.5 / 61.0 | 4435 / 3971 (-10%) |
| drawer-open-v3 | default | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 88.5 / 88.0 | 4039 / 4011 (-1%) |
| drawer-open-v3 | metaworld | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 88.5 / 88.0 | 4039 / 4011 (-1%) |
| button-press-topdown-v3 | default | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 65.5 / 65.0 | 3665 / 3758 (+3%) |
| button-press-topdown-v3 | metaworld | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 65.5 / 65.0 | 3665 / 3758 (+3%) |
| door-open-v3 | default | 63/64 | 63/64 | -0.05 to +0.05 | equivalent | 79.0 / 80.0 | 4430 / 4425 (-0%) |
| door-open-v3 | metaworld | 63/64 | 63/64 | -0.05 to +0.05 | equivalent | 79.0 / 80.0 | 4430 / 4425 (-0%) |
| peg-insert-side-v3 | default | 52/64 | 56/64 | -0.04 to +0.17 | not shown | 88.0 / 89.0 | 3452 / 2930 (-15%) |
| peg-insert-side-v3 | metaworld | 52/64 | 56/64 | -0.04 to +0.17 | not shown | 88.0 / 89.0 | 3452 / 2923 (-15%) |
| assembly-v3 | default | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 89.5 / 91.0 | 4306 / 4306 (+0%) |
| assembly-v3 | metaworld | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 89.5 / 91.0 | 4306 / 4306 (+0%) |

| pick-place-v3 | default | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 53.0 / 53.0 | 4535 / 4338 (-4%) |
| soccer-v3 | default | 57/64 | 60/64 | -0.04 to +0.13 | not shown | 79.0 / 70.5 | 2676 / 2742 (+2%) |
| sweep-into-v3 | default | 57/64 | 61/64 | -0.02 to +0.15 | not shown | 55.0 / 55.0 | 1686 / 1600 (-5%) |
| dial-turn-v3 | default | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 72.0 / 102.0 | 4099 / 3915 (-4%) |
| stick-push-v3 | default | 64/64 | 64/64 | -0.04 to +0.04 | equivalent | 32.0 / 32.0 | 790 / 1147 (+45%) |


What this shows:

- **Success** is equivalent within ±10 points on 9 of the 12 tasks and not
  shown on 3, different on none. On peg-insert-side, soccer and sweep-into
  metaworld-mjx's expert succeeds a few episodes *more* often (56 against
  52, 60 against 57, 61 against 57), and every interval contains zero; with
  experts that succeed about 85-90% of the time, 64 episodes are too few to
  show ±10 points. To rerun with more episodes on a GPU.
- **Steps to success** match within one or two steps, except dial-turn
  (median 102 against 72): its expert turns the dial more slowly on
  metaworld-mjx. **Open**, cause not yet found.
- **Returns** match on reach, drawer-open, door-open, assembly and soccer,
  but are lower on the tasks that hold a cylinder between box pads: push −11%,
  pick-place −4%, peg-insert-side −15%, sweep-into −5%, dial-turn −4%; and
  45% higher on stick-push, whose expert keeps the stick within its grasp
  condition for more of the episode after success. One step from the same
  states gives the same rewards on these tasks (above), so the gaps build up
  along the episode. The box-on-cylinder contact (differences.md) is the
  known cause of the tighter grasp; whether it explains all of these gaps is
  not yet shown.

**Code and harness of each row.** The first eight rows' tasks (reach to
assembly, both solvers) ran while the fixes were being made: reach, push,
drawer-open, button-press-topdown, door-open and peg-insert-side with
Meta-World's episodes reset from unfrozen draws, and on code before the pad,
quaternion and stick fixes, none of which touch these tasks' rewards, or
observations their experts read; assembly after its own fix and the pad fix,
with frozen draws. The last five rows (pick-place again, soccer, sweep-into,
dial-turn, stick-push) ran after the pad fix with frozen draws; soccer and
sweep-into before the quaternion fix (their experts read positions only),
stick-push after the stick fix. pick-place's first run, before the pad fix
(4535 / 4340), is in `docs/data/same-policy.jsonl`. Rows written from now on
record their commit.

## Not checked yet

- Anything on a GPU; MuJoCo Warp's CUDA path may differ from its CPU path.
- Learning: an agent trained from scratch on both sides, as gymnasium-mjx
  does with SAC. The expert checks show the tasks can be solved alike, not
  that they are learned alike.
- The other 39 tasks with the expert, and more episodes everywhere.
- Long open-loop drift (the same actions on both sides from the same reset).
- The MT and ML benchmark classes against Meta-World's task lists.

## Rerunning

```bash
uv run python tools/one_step.py --task pick-place-v3 --episodes 2 --every 20 --out rows.jsonl
uv run python tools/same_policy.py --task pick-place-v3 --episodes 64 --config default metaworld --out rows.jsonl
uv run python tools/report.py rows.jsonl
```

Without a GPU, prefix `JAX_PLATFORMS=cpu`. The raw rows behind every table
here are in `docs/data/`.

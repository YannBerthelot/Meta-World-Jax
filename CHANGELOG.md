# Changelog

## 0.1.0 (unreleased)

First version as metaworld-mjx, forked from MTCWorldMJX 0.4.0 (its PyPI
source distribution, imported unmodified as the first commit).

Results change against MTCWorldMJX on these tasks:

- assembly-v3: success and placement measured at the nut's centre, as in
  Meta-World (was the handle, 13 cm away).
- soccer-v3: success from the unscaled distance to the goal, as in Meta-World.
- pick-place, push-back, soccer, sweep, sweep-into, door-lock: rewards read
  the pads' current positions where Meta-World's `init_left_pad` and
  `init_right_pad` do (they are views into `data.xpos`).
- Every task with an object whose quaternion comes from a rotation matrix:
  the quaternion's sign is now SciPy's, as Meta-World observes.
- stick-push-v3, stick-pull-v3: the observed stick orientation is the stick's
  (was a static geom's).
- MT and ML benchmarks list their tasks in Meta-World's order
  (`ALL_V3_ENVIRONMENTS`). Goals are drawn task by task in that order, so
  `MT50(seed=s)` now gives each task other goals than before.
- A done lane of an MT vector environment restarts on a task drawn at every
  reset, autoresets included, uniformly with replacement, as Meta-World's
  `RandomTaskSelectWrapper`; ML lanes keep their task, as its
  `PseudoRandomTaskSelectWrapper`. A done lane used to go back to its own
  episode's start.
- sweep-into-v3: goals kept or refused against the fixed goal (0, 0.84), as
  Meta-World's rejection loop does (29 of 100,000 draws changed).
- `ML1(seed=None)`: the test goals are drawn with seed 1 and the train goals
  with seed 0; both used to be the same 50 goals.
- Every task: the hand follows its mocap target as C MuJoCo 3.10's weld
  does (MuJoCo Warp patched, `warp_weld`); the hand's position after reset
  moves by about 1.5e-4 m, to within 1.5e-7 m of Meta-World's (6e-5 on
  window-close-v3).

New: vector environments return the observation that ended an episode in
`info["final_obs"]`, the done lanes marked in `info["_final_obs"]`, as
Gymnasium's vector environments do (SAME_STEP autoreset).

A step that runs out of MuJoCo Warp's room for contacts (`naconmax`, one
buffer for all the environments stepped at once) or constraint rows
(`njmax`) now raises; MTCWorldMJX went on without the dropped contacts.

Also: model files restored to Meta-World 3.0.0's byte for byte (a camera had
been added); Continual World removed; MuJoCo pinned to 3.10; checks against
Meta-World in `tests/` and `tools/` (docs/checks.md); known differences in
docs/differences.md.

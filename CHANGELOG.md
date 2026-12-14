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

A step that runs out of MuJoCo Warp's room for contacts (`naconmax`, one
buffer for all the environments stepped at once) or constraint rows
(`njmax`) now raises; MTCWorldMJX went on without the dropped contacts.

Also: model files restored to Meta-World 3.0.0's byte for byte (a camera had
been added); Continual World removed; MuJoCo pinned to 3.10; checks against
Meta-World in `tests/` and `tools/` (docs/checks.md); known differences in
docs/differences.md.

# Changelog

## 0.1.0 (unreleased)

First version as metaworld-mjx, forked from MTCWorldMJX 0.4.0 (its PyPI
source distribution, imported unmodified as the first commit). The reference
is Meta-World 3.1.2 on MuJoCo 3.10. Against it, on 50 tasks at 256 episodes a
side, the expert's success is equivalent within ±5 points on 45 tasks and
different on none, and its return within ±5% on 40 tasks and different on 3
(docs/checks.md has per-task numbers, and why a lone "different" among 50 is
not a finding). Known differences: docs/differences.md.

Results change against MTCWorldMJX 0.4.0 on these tasks. "Upgrade" says what
to do where your code or results depend on the old behaviour.

Task code:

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
- stick-push-v3: success needs both pads pushing on the stick, the gripper
  open and the stick lifted 1 cm, as Meta-World's (was the gripper within 2 cm
  of the stick).
- pick-out-of-hole-v3: the reward pays 10 within 5 cm of the goal, as
  Meta-World's (was 2 cm).
- button-press-topdown-wall-v3: the reward's gripper term is 3.1.2's
  (`max(obs[3], 0)`); with 3.0.0's it stayed near 0.
- plate-slide-back-v3, plate-slide-side-v3: the cabinet stays where
  Meta-World's simulation keeps it (the port moved it).
- sweep-into-v3: goals kept or refused against the fixed goal (0, 0.84), as
  Meta-World's rejection loop does (29 of 100,000 draws changed).
- Goal sites (soccer-v3, stick-push-v3, basketball-v3, sweep-v3) are where
  Meta-World's are; only renders read them.

Resets:

- Every task resets as Meta-World does: a reset whose model edits survive,
  then a second reset that settles the hand. On 9 tasks (box-close,
  disassemble, door-lock, door-unlock, the four handle tasks, peg-unplug-side)
  that changes the start state. Upgrade: first observations, and so
  trajectories from a given reset vector, move on those 9 tasks.
- Given Meta-World's reset vector, the first observation agrees to a median of
  2.0e-7 over the 50 tasks (disassemble-v3 and box-close-v3, where something is
  knocked, are the exceptions; docs/differences.md).

Physics (MuJoCo Warp patched to follow C MuJoCo 3.10; docs/differences.md):

- A box on a cylinder takes C's multi-point contact search (Warp had one
  contact where C has up to five), Warp's GJK and EPA start follow C's on
  shallow contacts, box-box contacts follow C's, Meta-World's 1 mm gripper
  margins are kept (they were zeroed), and the hand's weld to its mocap target
  follows C's reference acceleration. Pad grasps of cylinders are no longer
  about 5 mm tighter than Meta-World's. Upgrade: returns on the grasping tasks
  move (docs/checks.md has them task by task); a patch applies only on the
  MuJoCo version it was written for (3.10), and the margins fall back to zero,
  with a warning, if one does not.
- Fixed geometry is placed at full float32 precision after a reset; on a GPU
  it was rounded to TF32, up to 0.24 mm off in 33 of 50 tasks.
- A step that runs out of MuJoCo Warp's room for contacts (`naconmax`, one
  buffer for all the environments stepped at once) or constraint rows
  (`njmax`) now raises; MTCWorldMJX went on without the dropped contacts.
  `VectorEnv` sizes 96 contact slots a lane. Upgrade: pass a larger
  `naconmax` in `SawyerXYZConfig` if a step raises.

MT and ML benchmarks and vector environments:

- MT and ML benchmarks list their tasks in Meta-World's order
  (`ALL_V3_ENVIRONMENTS`). Goals are drawn task by task in that order, so
  `MT50(seed=s)` now gives each task other goals than before. Upgrade: one-hot
  task ids and goals change.
- A done lane of an MT vector environment restarts on a task drawn at every
  reset, autoresets included, uniformly with replacement, as Meta-World's
  `RandomTaskSelectWrapper`; ML lanes keep their task, as its
  `PseudoRandomTaskSelectWrapper`. A done lane used to go back to its own
  episode's start.
- `ML1(seed=None)`: the test goals are drawn with seed 1 and the train goals
  with seed 0; both used to be the same 50 goals.
- Vector environments return the observation that ended an episode in
  `info["final_obs"]`, the done lanes marked in `info["_final_obs"]`, as
  Gymnasium's vector environments do (SAME_STEP autoreset); there is no
  `final_info`.
- `VectorEnv(num_envs=1)` traces.

Also: model files are Meta-World 3.1.2's byte for byte; Continual World
removed; MuJoCo pinned to 3.10; checks against Meta-World in `tests/` and
`tools/` (docs/checks.md); known differences in docs/differences.md.

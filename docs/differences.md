# Where metaworld-mjx differs from Meta-World

Meta-World 3.0.0 on MuJoCo's C library is the reference: its model files,
unmodified, and its task code translated to JAX. These are the places where
results still differ, why, and what is done about each. The measured effect of
each is in [checks.md](checks.md).

## Provenance

metaworld-mjx is a fork of MTCWorldMJX 0.4.0, a port by its own authors. The
fork was made from the PyPI source distribution, whose upstream repository
could not be reached on 2026-12-14. The distribution is this repository's
first commit, unmodified (sha256 in `NOTICE`), so every change since is in the
history. Its parity tests could not be rerun: they import a helper,
`tests/parity_utils.py`, that the distribution does not ship. This fork's
checks were written from scratch against Meta-World.

## Physics: MuJoCo Warp only, float32

The tasks step on MuJoCo Warp, MJX's GPU physics. MJX's pure-JAX physics
cannot load them: it has no collider for a cylinder on a box, and every task
has one (the gripper's box pads on cylindrical objects and parts). MuJoCo Warp
computes in float32; C MuJoCo, in Meta-World, in float64. Warp also runs on
the CPU, slowly, which the checks use where no GPU is at hand.

## Contacts

- **A box on a cylinder: one contact where C MuJoCo has four.** The gripper's
  pads are boxes; pucks, pegs and handles are often cylinders. C MuJoCo's
  multi-point CCD gives four contacts per pad on such an object; MuJoCo Warp
  gives one. With one contact a pad settles deeper: holding the puck in
  push-v3, the gripper's opening (observation index 3) reads 0.45 on
  metaworld-mjx against 0.52 on Meta-World, about 5.5 mm narrower, steadily
  while the object is held. Meta-World's own simulation, run with this
  package's other changes (margins zeroed, native CCD off, 6 solver
  iterations), still reads 0.50: the remaining gap is Warp's contact. Success
  and steps to success match on the tasks checked; returns are lower where
  rewards read the gripper's opening (push-v3 11%, pick-place-v3 4%; checks).
  **Open.** The fix is a Warp collider that gives C's contacts for this pair,
  as gymnasium-mjx does for a capsule on a cylinder; until then, compare
  returns with Meta-World's on grasping tasks with care.
- **Contact margins of the gripper zeroed.** Meta-World's gripper pads and
  claws have a 1 mm margin (contact starts 1 mm before touching). MuJoCo Warp
  refuses a margin on a pair that takes multi-point contacts, which Meta-World's
  models leave on, so every margin is set to 0. In Meta-World's own
  simulation this changes the held puck's gripper reading from 0.525 to
  0.505, with no change in return.
- **Native CCD off.** The models are loaded with `mjDSBL_NATIVECCD`, which in
  MuJoCo Warp sends a box on a box to its primitive collider (per-point
  depths, as C MuJoCo); the convex collider gave a whole patch one depth and
  let the fingers close through grasped boxes. In C MuJoCo this flag changes
  nothing measurable on these tasks.
- **Static geometry moved at reset.** MuJoCo Warp places geoms of bodies
  welded to the world once, when its data is made, and never again; tasks
  that move such a body at reset (a peg, a shelf, a goal wall) would collide
  where it was. `StaticGeoms.refresh` recomputes those poses after each reset.

## Solver

Meta-World's models ask for Newton's solver with 50 iterations, 50 line-search
iterations and a tolerance of 1e-10. `make()` defaults to 6 and 6, for speed;
pass `SawyerXYZConfig(solver_iterations=50, ls_iterations=50)` for
Meta-World's. On every check so far the two settings give the same success
rates, and one step from Meta-World's states gives the same values (from its
warm start, Newton converges well within 6 iterations).

## Resets

- **Random draws** follow Meta-World's distributions, including its
  rejection loops (an object at least 15 cm from its goal, and so on), not its
  generator's stream: a reset is a sample of the same distribution, not the
  same sample for the same seed. Given Meta-World's reset vector
  (`reset(key, rand_vec)`), the reset is Meta-World's to 2e-3 (checks).
- **Pucks settled by the hand, push-v3 and push-wall-v3.** Meta-World places
  the puck at the height it settles to while the hand is reset. On Warp it
  settles about a hundredth of a millimetre elsewhere; the port measures that
  offset once, with C MuJoCo, when the task is built, and adds it. This is the
  only place where C MuJoCo runs, and only at construction.
- **peg-unplug-side-v3.** Meta-World's reset runs the task's reset twice and
  leaves the plug spinning from the first; Warp does not reproduce that
  angular velocity (up to 7 rad/s at reset). Positions match.

## Rewards and info

- **`grasp_success`** is a diagnostic in `info`, used by neither the reward
  nor success. On many tasks Meta-World's includes a contact query
  (`touching_main_object`) that the port leaves out, and on soccer-v3,
  sweep-v3 and sweep-into-v3 the port reports 0. Its thresholds also differ on
  pick-place-v3. Do not report it from this package.
- **Unstable simulation.** When MuJoCo reports instability, Meta-World returns
  the last stable observation with reward 0; metaworld-mjx has no such check.
- **Time limit.** Meta-World raises an error past 500 steps; metaworld-mjx
  sets `truncated` at 500 and leaves resetting to the caller.

## Fixed in this fork

- **assembly-v3 measured success at the wrong point** (fixed in 8616f88).
  Meta-World measures placement and success at the nut's centre (site
  `RoundNut`); the port used the handle (site `RoundNut-8`), 13 cm away. One
  step from Meta-World's states disagreed on the success flag in 43 of 80
  states; after the fix, in none.
- **The model files are Meta-World's, byte for byte.** The port had added a
  camera to `xyz_base.xml`; it is removed (no effect on physics).

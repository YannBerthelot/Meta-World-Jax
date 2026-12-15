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
  while the object is held. Success and steps to success match on the tasks
  checked; returns are lower where rewards read the gripper's opening (push-v3
  11%, pick-place-v3 4%; checks). **Open.** In Meta-World's own simulation
  (`tools/held_grip.py`, push-v3, 8 episodes, `docs/data/held-grip.jsonl`) the
  held puck reads 0.524 as shipped and 0.505 with this package's other changes
  to the model (margins zeroed, native CCD off, 6 solver iterations), with 7.4
  pad-puck contacts; turning off C MuJoCo's multi-point search as well
  (`mjDSBL_MULTICCD`) leaves 1.9 contacts, one per pad as on Warp, and reads
  0.458, against Warp's 0.449. Of the gap of 0.075, the model changes account
  for 0.019, the missing search for 0.047, and 0.009 is left. The cause, read
  in MuJoCo 3.10.0's sources: for a box on a cylinder, C MuJoCo's `mjc_Convex`
  (`engine_collision_convex.c`) finds one contact, then rotates both geoms by
  ±1e-3 rad about the contact's two tangent axes, searches again four times,
  and keeps each new point farther than 1e-3 of the smaller bounding radius
  from the others, at the first point's depth (the "multiCCD" that
  `mjDSBL_MULTICCD` turns off). MuJoCo Warp has no such search: its
  multi-point contacts come from EPA polygon clipping, which it allows only
  between boxes and meshes (`mujoco_warp/_src/collision_gjk.py`, end of
  `epa_phase`). The fix is to give Warp's convex collider C's perturbation
  search for this pair, as gymnasium-mjx patches Warp's capsule on a plane;
  until then, compare returns with Meta-World's on grasping tasks with care.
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
- **Room for contacts and constraints.** MuJoCo Warp gives all the
  environments stepped at once (vmapped) one buffer of `naconmax` contact
  slots, and each environment `njmax` constraint rows; what does not fit is
  dropped and the physics goes on without it, with only a printed warning.
  C MuJoCo grows its buffers as needed. A step that runs out now raises
  (`mjx_env.step`, since d7b8877): size `naconmax` in `SawyerXYZConfig` for
  the number of environments stepped together (checks.md gives what each
  task's expert uses).
- **Static geometry moved at reset.** MuJoCo Warp places geoms of bodies
  welded to the world once, when its data is made, and never again; tasks
  that move such a body at reset (a peg, a shelf, a goal wall) would collide
  where it was. `StaticGeoms.refresh` recomputes those poses after each reset.

## Unexplained

- **dial-turn-v3's expert succeeds later**: median 102 steps against 72, with
  the same success rate. One step from Meta-World's states gives its values
  (reward gap 3e-4 at the median), so the difference builds up along the
  episode. **Open.**

## Solver

Meta-World's models ask for Newton's solver with 50 iterations, 50 line-search
iterations and a tolerance of 1e-10. `make()` defaults to 6 and 6, for speed;
pass `SawyerXYZConfig(solver_iterations=50, ls_iterations=50)` for
Meta-World's. On every check so far the two settings give the same success
rates, and one step from Meta-World's states gives the same values (from its
warm start, Newton converges well within 6 iterations).

Warp solves the whole scene at once, not per island: `mujoco/mjx/_src/io.py:275`
sets `mjDSBL_ISLAND` when mujoco_warp's `ENABLE_ISLANDS` is False, and the port
inherits that. On C MuJoCo with and without the flag, Meta-World's expert on
push-v3 gives the same mean return, success count and median steps; 62 of 64
episodes are bit-identical (`tools/islands.py`).

## Rendering only

door-lock-v3, door-unlock-v3, faucet-open-v3 and faucet-close-v3 place their
two goal-marker sites differently from Meta-World's: the port moves the marker
of the goal that is not the task's 10 m away (and puts the other on the goal);
Meta-World leaves it where the XML puts it (`RENDERING_ONLY_SITES` in
`tools/model_diff.py`). basketball-v3 and sweep-v3 write their goal into
`site_pos` of a site compiled in its body's frame, which C MuJoCo never reads;
the port keeps the compiled offset, and `site_xpos` is Meta-World's
(`tests/test_goal_sites.py`). No observation, reward or contact reads them, so
only renders show it.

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
- **Reset vectors as Meta-World's benchmarks use them.** Meta-World's reset
  runs the task's reset twice. With a frozen vector (`set_task`, as in every
  MT and ML benchmark) both runs place the same task. Unfrozen, the two runs
  draw two vectors, and dial-turn-v3 keeps its push point from the first. The
  port, and the checks, follow the frozen behaviour.
- **The second reset.** Meta-World's reset runs reset_model, mj_resetData,
  reset_model: the second call settles the hand with the bodies the first
  call moved and every joint back at its model value. On 9 tasks that changes
  the start (`tools/reset_sequence.py`, C MuJoCo, 64 draws): the box tilts or
  knocks box-close's lid, the peg knocks disassemble's nut, the door stops
  the hand on door-lock and door-unlock, the handle stops the gripper on the
  four handle tasks, the box sets peg-unplug-side's plug spinning; on the
  other 41 one call or two give the same start, to 2.2e-4. The port settles
  every task as the second call does, from mj_resetData's defaults; the first
  call's settle leaves nothing (in C, skipping it changes no reset) and is
  skipped. Where something is knocked, float32 Warp knocks it a little
  differently: disassemble's nut up to 0.9 in its quaternion, box-close's lid
  up to 4.5e-3, peg-unplug-side's plug spin by a median 0.01 rad/s and, in
  one or two draws of 64, by 9 to 50 rad/s depending on the CPU (Meta-World's
  spins reach 32 rad/s).

- **Vector environments' `final_obs`.** Gymnasium's vector environments put
  `None` in `final_obs` on lanes that are not done, keep a done lane's step
  info in `final_info` and give the reset's info at the top level. The port's
  arrays keep their shape: `final_obs` holds every lane's last observation
  and `_final_obs` marks the done lanes; there is no `final_info` (the step's
  reward, metrics and done flags stay in the state), and `info` holds the
  reset's values on done lanes.

## Rewards and info

- **stick-push-v3's success needs the gripper to touch the stick.** Meta-World
  counts success only while both pads push on the stick (`touching_main_object`,
  from the contacts' constraint forces) with the gripper open and the stick
  lifted. The port tests that the gripper is within 2 cm of the stick instead.
  **Open**: MuJoCo Warp keeps one contact buffer for all the environments
  stepped at once, so the same test needs the environment's index inside the
  step. Its effect is measured in checks.md.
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

- **Object quaternions' sign** (fixed in 5c4e3e9). Meta-World converts
  rotation matrices with SciPy, which makes the component matching the
  largest of the trace and the diagonal positive; the port always made w
  positive. Same rotation, different numbers in the observation (up to 2;
  soccer's rolling ball, 1.5).
- **The stick's orientation, stick-push and stick-pull** (fixed in 97135c0).
  The port looked up a geom named "stick", which does not exist; index -1
  read a static geom, so the observed stick never turned (gap 0.12).
- **Pads' "initial" positions** (fixed in cad2b71). Meta-World's
  `init_left_pad` and `init_right_pad` are views into `data.xpos`, stored once
  when the environment is built, so they always hold the pads' current
  positions. Six tasks' rewards read them (pick-place, push-back, soccer,
  sweep, sweep-into, door-lock); the port used the positions at reset. On
  sweep-into, after the puck entered the hole, rewards differed by 1.4.
- **soccer-v3's success** (fixed in 10b9cb8) read the x-scaled distance of the
  reward; Meta-World's reads the plain distance. The success flag disagreed in
  7 of 20 states.
- **assembly-v3 measured success at the wrong point** (fixed in 8db3b1e).
  Meta-World measures placement and success at the nut's centre (site
  `RoundNut`); the port used the handle (site `RoundNut-8`), 13 cm away. One
  step from Meta-World's states disagreed on the success flag in 43 of 80
  states; after the fix, in none.
- **The model files are Meta-World's, byte for byte.** The port had added a
  camera to `xyz_base.xml`; it is removed (no effect on physics).
- **The hand's weld to its mocap target** (fixed in efdf092, `warp_weld`).
  C MuJoCo 3.10 subtracts Jdot v from a weld row's reference acceleration,
  with the state's own body velocities (`mj_Jdotv`). MuJoCo Warp 3.10 read
  the previous substep's velocities (its `make_constraint` runs before
  `com_vel`) and took the wrong sign in part of the rotational term (fixed
  in Warp 3.12); the patch puts both as C has them. From C's inputs,
  Warp's weld rows departed from C's in all 50 tasks (`tools/stage_diff.py`,
  4,294 of 15,000 states, per task worst median 0.29, up to 15.9 on
  window-close); after, in 3 states (largest 6e-4). The hand ended the
  50-step hand reset 1.5e-4 m from Meta-World's (1.8e-4 on faucet-close,
  2.2e-4 on window-close); after, the reset observation is Meta-World's to
  2e-7, but for push and reach (5.5e-6, the puck's quaternion) and
  window-close (6e-5, open). One step from Meta-World's states, the largest
  hand gap went from 3.6e-5 to 3.1e-7 on reach, 4.2e-4 to 3.6e-7 on
  faucet-close, 2.8e-3 to 8.4e-4 on window-close; the largest reward gap
  from 1.6e-3 to 1.2e-5, 3.1e-3 to 8.2e-6 and 3.7e-2 to 5.1e-3 (bob CPU,
  `docs/data/one-step-cpu-weld.jsonl`, `drift-cpu-weld.jsonl`).

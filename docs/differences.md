# Where metaworld-mjx differs from Meta-World

Meta-World 3.1.2, on MuJoCo 4.1's C library, is the reference: its model
files, unmodified, and its task code translated to JAX. This page is true at
commit `9c522e7`, where the full recheck on MuJoCo 4.1 ran, with the fixes
up to `310505f`; figures marked 3.10 are from the previous recheck, at
`973aff4`. It lists what still differs and
why, then what was fixed and by how much. The measured effect of each is in
[checks.md](checks.md); read that page's "How to read the verdicts" first,
since a lone "different" among 50 tasks is not a finding on its own.

## Provenance

metaworld-mjx is a fork of MTCWorldMJX 0.4.0, a port by its own authors. The
fork was made from the PyPI source distribution, whose upstream repository
could not be reached on 2026-12-14. The distribution is this repository's
first commit, unmodified (sha256 in `NOTICE`), so every change since is in the
history. Its parity tests could not be rerun: they import a helper,
`tests/parity_utils.py`, that the distribution does not ship. This fork's
checks were written from scratch against Meta-World.

## The oracle's MuJoCo version

Meta-World 3.1.2 pins MuJoCo 3.3.0 on Python below 3.14; the checks run it on
4.1, the engine release the port is built on. Meta-World's own results move
with that release: between 3.3.0 and 4.1 its expert's return changes by 10%
or more on 9 tasks (plate-slide-side-v3 +39%, door-unlock-v3 +30%,
stick-push-v3 -29%, sweep-into-v3 -23%, button-press-v3 -22%, and four more),
and its success rate by more than chance on 5 (shelf-place-v3 248 to 228 of
256, and four more; checks.md, "Meta-World's own spread between MuJoCo
releases"). If you compare results with Meta-World's, state its MuJoCo
version.

## Physics: MuJoCo Warp only, float32

The tasks step on MuJoCo Warp, MJX's GPU physics. MJX's pure-JAX physics
cannot load them: it has no collider for a cylinder on a box, and every task
has one (the gripper's box pads on cylindrical objects and parts). MuJoCo Warp
computes in float32; C MuJoCo, in Meta-World, in float64. Warp also runs on
the CPU, slowly.

- **Warp patches.** On MuJoCo 3.10 the port carried five patches to MuJoCo
  Warp (`warp_multiccd`, `warp_gjk`, `warp_boxbox`, `warp_margins`,
  `warp_weld`). MuJoCo Warp 4.1 does what each fixed upstream, checked by the
  patch's own test against C 4.1 without it, and they are deleted (below).
  Two patches remain on 4.1: `warp_flush`, shallow overlaps of curved geoms,
  which Warp 4.1's float32 GJK drops and C keeps, and `warp_cylinder_edge`,
  a cylinder's side edge placed as C places it. Each rebuilds Warp's code
  from its source with anchored edits, is gated to MuJoCo 4.1, fails an
  assertion rather than apply to code that does not match, and `warp_flush`
  stays off, with a warning, if Warp built a convex kernel before
  metaworld-mjx applied it (`warp_patches.apply_warp_patches()`). What each
  patch does and what it fixed is under "Fixed in this fork".
- **Float32 noise floor.** Rounding Meta-World's start state to float32
  (`tools/fp_floor.py`) changes no episode's success on the 50 tasks and keeps
  48 tasks' mean return within 5%; checks.md ("Episode by episode, and the
  float32 noise floor") reads the port against it.
- **Runs on a GPU are not repeatable by default.** The same inputs, run twice,
  diverge on an L40S (on 3.10, reach-v3 and push-v3 from step 395 with one
  world, from step 1 with 16; drawer-open-v3 by 3e-7); on the CPU they repeat
  bit for bit. A single run
  is one draw (checks.md). The cause is MuJoCo Warp's: it hands out contact and
  constraint slots with atomic counters, so their order changes from run to
  run, and it sums forces, inertia and the solver's products with float atomic
  adds, whose order changes the last bits. MuJoCo 3.10's Warp has no way to
  fix the order (XLA's deterministic ops do not reach Warp's kernels). MuJoCo
  Warp 4.1 adds one, `opt.deterministic = DeterminismType.ALL` (sorted contacts,
  canonical constraint rows, order-invariant atomics; upstream issues 562 and
  1925), with an open issue under CUDA graph capture at 1,024 worlds or more
  (2090). The port, on 4.1, offers it as an opt-in,
  `SawyerXYZConfig(deterministic=True)`, off by default for speed (checks.md,
  "Speed"). On 4.1 at 16 worlds the default mode still differs from step 1,
  and the deterministic mode repeats bit for bit (reach, push, drawer-open,
  500 steps; checks.md, "Run to run on a GPU"). Warp's CPU backend
  (`JAX_PLATFORMS=cpu`) repeats bit for bit, rechecked on 4.1 at `f849761`.

## Contacts

- **Contact margins.** Meta-World's gripper pads and claws have a 1 mm margin
  (contact starts 1 mm before touching). They are kept. MuJoCo Warp 3.10
  refused a margin on a pair that takes multi-point contacts and the
  `warp_margins` patch let it through; Warp 4.1 takes them upstream
  (tests/test_warp_margins.py, against C 4.1). Model diff finds no margin
  that differs.
- **Native CCD off.** The models are loaded with `mjDSBL_NATIVECCD`. In
  MuJoCo Warp this only sends a box on a box to its primitive collider, as C's
  `mjc_BoxBox` is. It does not do that in C: there the flag would send convex
  pairs to libccd and change results (button-press-v3 takes 134 to 141 steps
  instead of 60), and Meta-World runs with it on. An earlier version of this
  page said the flag changes nothing in C; that was wrong. Warp's multi-point
  search (below) runs for the pairs C runs it on with native CCD on.
- **Islands off.** Warp solves the whole scene at once, not per island:
  `mujoco/mjx/_src/io.py:275` sets `mjDSBL_ISLAND` when mujoco_warp's
  `ENABLE_ISLANDS` is False. On C MuJoCo 4.1 with and without the flag,
  Meta-World's expert on all 50 tasks (64 episodes each, `f849761`) gives equal
  success counts on every task; mean return moves by 1% or more on 3 tasks
  (coffee-push -2.1%, box-close +1.8%, peg-unplug-side +1.3%) and the median
  steps on one (disassemble, by 1 step). 1,244 of 3,200 episodes are
  bit-identical (`tools/islands.py`, checks.md "Islands").
- **Room for contacts and constraints.** MuJoCo Warp gives all the
  environments stepped at once one buffer of `naconmax` contact slots, and each
  environment `njmax` constraint rows; what does not fit is dropped, with only
  a printed warning. C MuJoCo grows its buffers. A step that runs out raises
  (`mjx_env.step`, since d7b8877); `VectorEnv` sizes 96 slots a lane, 1.5 times
  the most one world held when measured (63, button-press-v3); the expert's
  most on the GPU is 61 (checks.md).
- **The plate-slide puck's table contacts are excluded** (plate-slide-v3,
  -back, -side, -back-side). The puck slides on two joints with its bottom
  flush with the table top, so its four table contacts sit at distance
  exactly 0, and with no joint along their normal they carry no force: C
  MuJoCo 4.1 keeps them with zero force over the whole expert episode, C 3.10
  drops them. MuJoCo Warp's float32 puts the puck 1.4e-8 m into the table, and
  any overlap, 14 nm or 1 µm, turns the table's friction on (in C itself, the
  expert's first 150 steps then end with the puck 4 cm short). The port
  excludes the pair (`EXCLUDED_PAIRS`; the puck's unnamed body takes the name
  `puck`). One step from Meta-World's states on plate-slide-v3: hand and puck
  gaps 1.1e-3 and 1.9e-3 before, 2.5e-7 and 7.6e-8 after
  (tests/test_flush_table_contacts.py). No other task has a contact at
  distance exactly 0 along Meta-World's expert (200 steps, seed 0).
- **Open: the button rubs its housing in C 4.1.** In the button-press tasks
  C 4.1 finds the button's sides touching its housing at -1e-10 to -9e-9 m,
  float64 rounding of a flush fit, and, with no joint along their normal,
  those contacts carry up to 66 N of normal force and as much friction
  (button-press-wall-v3, two episodes). C 3.10 found none. Float32 cannot
  place overlaps that small (its rounding near 0.8 m is 6e-8 m), and Warp
  has none. With the cylinder-edge patch the four button tasks' expert returns
  agree (button-press-wall-v3 +1.8%, paired interval +0.1% to +3.4%, at
  9c522e7; 11.6% higher before the patch), but the contacts still differ
  (below).
- **Static geometry moved at reset.** MuJoCo Warp places geoms of bodies
  welded to the world once, when its data is made; tasks that move such a body
  at reset (a peg, a shelf, a goal wall) would collide where it was.
  `StaticGeoms.refresh` recomputes the poses after each reset, at full float32
  precision (a GPU rounds to TF32 otherwise; below).
- **Open: contacts that still differ.** Along Meta-World's expert (4 episodes
  a task; contact pairs in checks.md), on MuJoCo 4.1 at 9c522e7 C has a
  contact where Warp has none in 3,777 pair-states: 1,600 are plate-slide's
  puck on the table, excluded on purpose (above), and 2,161 the button
  against its housing in the four button tasks (above; their returns agree).
  Where both touch, the deepest point's depth agrees to 3.5e-4 m except two
  pairs in button-press-wall-v3, the left pad and claw against the button
  (up to 5.2e-2 m; not yet explained). Found when the patches were made and
  not remeasured: a margined box on a flat mesh puts about 6% of Warp's points
  on a neighbouring vertex (0.5 to 1.4 cm from C's); a margined pad on a box
  gave 6 points against C's 5 in 5 of 56 poses; a cube resting on the floor
  within a few micrometres gets 4 to 5 points in Warp where C's float64
  rounding picks an edge axis and gives 3 (bin-picking-v3, 6 of 64 starts).

## Unexplained

At `9c522e7` (MuJoCo 4.1, 256 episodes a side, default solver; checks.md):

- **window-open-v3's return** is the one interval that excludes 0: -2.9%
  (-5.6% to -0.3%). Paired, from the same reset vectors, it is -0.01% to
  +0.00%, and one step from Meta-World's states agrees to 1.3e-5: the unpaired
  gap is the spread between two sets of resets.
- **Success on hand-insert-v3 and box-close-v3** excludes 0 unpaired (244
  against 251, 248 against 240 of 256); paired, -0.003 to +0.010 and -0.024 to
  +0.008. Meta-World's own result on these two moved by 12 and 23 episodes of
  256 between C 3.10 and C 4.1, on the same resets.
- **push-back-v3**: return -4.9% (-15.6% to +5.8%) unpaired, -6.93% to
  +1.35% paired, neither inside ±5% nor different from 0; median steps to
  success 85 against Meta-World's 90, the one task whose median differs by
  more than 4. One step agrees to 2.9e-4. **Open**, cause not found.
- **Success not shown equal on 4 tasks** (door-open-v3, soccer-v3,
  stick-pull-v3, sweep-into-v3): the intervals contain 0 and are wider than
  ±5 points. The width comes from power, not a difference found.
- **Returns not shown equal on 9 tasks** (box-close-v3, coffee-push-v3,
  lever-pull-v3, plate-slide-back-side-v3, push-back-v3, shelf-place-v3,
  soccer-v3, stick-pull-v3, sweep-into-v3), for the same reason; 294 to 1,473
  episodes a side would be needed for ±5% (checks.md).

## Solver

Meta-World's models ask for Newton's solver with 50 iterations, 50 line-search
iterations and a tolerance of 1e-10. `make()` defaults to 6 and 6, for speed;
pass `SawyerXYZConfig(solver_iterations=50, ls_iterations=50)` for
Meta-World's. At 256 episodes on 50 tasks (4.1, `9c522e7`) the two settings
give the same verdicts but on three tasks, each at the edge of an interval:
box-close-v3's success (different on `default`, the interval ending at
-0.0001; not shown equal on `metaworld`), shelf-place-v3's success and
peg-unplug-side-v3's return (not shown equal on `metaworld` only); one step from Meta-World's states gives the same values (from
Meta-World's warm start, Newton converges well within 6 iterations). Since 6 iterations
is the intended limit, the port turns off MuJoCo Warp's warning that the solver
reached it (`opt._impl.warn_overflow`, the ITERATIONS bit); its other overflow
warnings stay on.

## Rendering only

door-lock-v3, door-unlock-v3, faucet-open-v3 and faucet-close-v3 place their
two goal-marker sites differently from Meta-World's: the port moves the marker
of the goal that is not the task's 10 m away (and puts the other on the goal);
Meta-World leaves it where the XML puts it (`RENDERING_ONLY_SITES` in
`tools/model_diff.py`). basketball-v3 and sweep-v3 write their goal into
`site_pos` of a site compiled in its body's frame, which C MuJoCo never reads;
the port keeps the compiled offset, and `site_xpos` is Meta-World's
(`tests/test_goal_sites.py`). No observation, reward or contact reads these
sites, so only renders show it. Model diff: these 6 tasks' `site_pos` are the
only fields that differ beyond the solver settings and flags, and every
difference is documented.

## Resets

- **Random draws** follow Meta-World's distributions, including its rejection
  loops (an object at least 15 cm from its goal, and so on), not its
  generator's stream: a reset is a sample of the same distribution, not the
  same sample for the same seed. Given Meta-World's reset vector
  (`reset(key, rand_vec)`), the first observation is Meta-World's to a median
  of 2.0e-7 over the 50 tasks (GPU); the largest is disassemble-v3's, below.
- **Values read right after the hand settle, push-v3, push-wall-v3 and
  peg-insert-side-v3.** Meta-World places push's puck at the height it settles
  to while the hand is reset, and peg-insert-side reads its peg head there,
  after the peg drops onto the table (C MuJoCo 4.1 slides it 1.0e-5 m in x as it
  lands, from friction that grows out of rounding; C 3.10 and Warp, 8e-9 m). On
  Warp both come out about a hundredth of a millimetre elsewhere; the port
  measures each offset once, with C MuJoCo on Meta-World's own model, when the
  task is built, and adds it. These are the only places where C MuJoCo runs,
  and only at construction.
- **Reset vectors as Meta-World's benchmarks use them.** Meta-World's reset
  runs the task's reset twice. With a frozen vector (`set_task`, as in every
  MT and ML benchmark) both runs place the same task. Unfrozen, the two runs
  draw two vectors, and dial-turn-v3 keeps its push point from the first. The
  port, and the checks, follow the frozen behaviour.
- **The second reset.** Every task resets as Meta-World's does: a
  `reset_model` whose model edits survive, `mj_resetData`, then a second
  `reset_model` that settles the hand for 50 steps. In C, 35 of 50 tasks start
  bitwise the same with one call or two; on 9 the second call changes the
  start (`tools/reset_sequence.py`, 64 draws): the box tilts or knocks
  box-close's lid, the peg knocks disassemble's nut, the door stops the hand on
  door-lock and door-unlock, the handle stops the gripper on the four handle
  tasks, the box sets peg-unplug-side's plug spinning. The port runs the
  second call on all 50 (the first call's hand settle is skipped; in C that
  changes no reset). Where something is knocked, float32 Warp knocks it
  differently: disassemble-v3's nut up to 0.9 in its quaternion, box-close-v3's
  lid up to 4.5e-3, peg-unplug-side-v3's plug spin by a median 0.01 rad/s and,
  in one draw of 64, by 9 to 50 rad/s. The port's second reset keeps
  `qacc_warmstart`, `ctrl` and `act`, which `mj_resetData` zeroes. **Open.**
- **Arm joints at reset.** Meta-World's wrist still moves at up to 1.7 rad/s
  at the start of an episode (the arm is not settled); the port's joint
  velocities were 3.9e-2 rad/s off before the weld fix and have not been
  remeasured. **Open.**
- **Vector environments.** On the step that ends an episode, `final_obs` holds
  the step's last observation, and `_final_obs` marks the done lanes, as
  Gymnasium's vector environments do in SAME_STEP mode. Gymnasium puts `None`
  in `final_obs` on lanes that are not done and keeps a done lane's step info
  in `final_info`; the port's arrays keep their shape, `final_obs` holds every
  lane's last observation, there is no `final_info` (the step's reward,
  metrics and done flags stay in the state), and `info` holds the reset's
  values on done lanes.
- **MT and ML benchmarks.** Task lists in Meta-World's order
  (`ALL_V3_ENVIRONMENTS`); a done MT lane restarts on a task drawn uniformly
  with replacement at every reset, autoreset included, as
  `RandomTaskSelectWrapper` does, and an ML lane keeps its task, as
  `PseudoRandomTaskSelectWrapper` does; `ML1(seed=None)` draws test goals
  other than the train goals. Goals are drawn by the port's own generator, not
  Meta-World's stream (above).

## Rewards and info

- **`grasp_success`** is a diagnostic in `info`, used by neither the reward
  nor success. On many tasks Meta-World's includes a contact query
  (`touching_main_object`) that the port leaves out (stick-push-v3's has it),
  and on soccer-v3, sweep-v3 and sweep-into-v3 the port reports 0. Its
  thresholds also differ on pick-place-v3. Do not report it from this package.
- **Unstable simulation.** When MuJoCo reports instability, Meta-World returns
  the last stable observation with reward 0; metaworld-mjx has no such check.
- **Time limit.** Meta-World raises an error past 500 steps; metaworld-mjx
  sets `truncated` at 500 and leaves resetting to the caller.

## Fixed in this fork

Numbers are at the commit named, from its message, with the recheck's result
at `973aff4` where it measures the same thing.

**Task code.**

- **Object quaternions' sign** (5c4e3e9). Meta-World converts rotation
  matrices with SciPy, which makes the component matching the largest of the
  trace and the diagonal positive; the port always made w positive. Same
  rotation, different numbers in the observation (up to 2; soccer's rolling
  ball, 1.5).
- **The stick's orientation, stick-push and stick-pull** (97135c0). The port
  looked up a geom named "stick", which does not exist; index -1 read a static
  geom, so the observed stick never turned (gap 0.12).
- **Pads' "initial" positions** (cad2b71). Meta-World's `init_left_pad` and
  `init_right_pad` are views into `data.xpos`, so they always hold the pads'
  current positions. Six tasks' rewards read them (pick-place, push-back,
  soccer, sweep, sweep-into, door-lock); the port used the positions at reset.
  On sweep-into, after the puck entered the hole, rewards differed by 1.4.
- **soccer-v3's success** (10b9cb8) read the x-scaled distance of the reward;
  Meta-World's reads the plain distance. The success flag disagreed in 7 of 20
  states.
- **assembly-v3 measured success at the wrong point** (8db3b1e). Meta-World
  measures at the nut's centre (site `RoundNut`); the port used the handle
  (`RoundNut-8`), 13 cm away. One step from Meta-World's states disagreed on
  the success flag in 43 of 80 states; after, in none.
- **pick-out-of-hole-v3 paid 10 only within 2 cm of the goal** (db7f01d).
  Meta-World's reward tests `TARGET_RADIUS` inherited from the base class,
  0.05, not the class's 0.02. Expert return (128 episodes) 2,594 before, 3,698
  after, Meta-World 3,892; at `973aff4` -0.1%.
- **stick-push-v3's success needs both pads on the stick** (c1e28a6, with
  `mjx_env.contact_force`, f6e044f, which reads the pad's contact force per
  world under vmap). Success and `grasp_success` ask for
  `touching_main_object`, the gripper open and the stick lifted 1 cm, as
  Meta-World does; the port had a 2 cm distance test. One step from
  Meta-World's states: success disagreed in 8 of 20 states, in 0 after (0 of
  200 over 10 episodes); at `973aff4`, 0 of 500. This closes the entry that was
  "Open" on this page before; expert return -0.5% at `973aff4`.
- **button-press-topdown-wall-v3's gripper term** (b2c9201). 3.1.2's reward
  reads `tcp_closed = max(obs[3], 0)` where 3.0.0 read `1 - obs[3]`; with the
  old term the wall task's reward stayed near 0 with the gripper held open.
  At `973aff4` -0.1%.
- **plate-slide-back-v3 and plate-slide-side-v3 left the cabinet where
  Meta-World's simulation keeps it** (0cae137). Meta-World's reset writes the
  cabinet into `data.xpos`, which the next forward pass recomputes, so it never
  moves; the port moved it 25 cm and 4.7 cm. Expert success (256 episodes) 0
  and 239 before, 256 and 256 at `973aff4`.
- **Goal sites** (soccer 0d00da9, stick-push 2a5c7ba, same-frame sites
  a2355fd): `site_xpos` of the goal is Meta-World's to 1e-6 (was 0.087 m,
  1.0e-3 m and 0.8 m off); no physics reads them.
- **The model files are Meta-World 3.1.2's, byte for byte** (a test checks
  it). 3.1.2's `xyz_base.xml` has a camera, `corner4`, that 3.0.0's lacked.

**MuJoCo Warp, each a patch.**

- **A box on a cylinder: C's multi-point search** (eee70df, `warp_multiccd`).
  C MuJoCo 3.10's `mjc_Convex` finds one contact, then rotates both geoms by
  ±1e-3 rad about the contact's tangent axes, searches four more times and
  keeps each new point farther than 1e-3 of the smaller bounding radius from
  the others, at the first point's depth. Warp had no such search: one contact
  where C gets up to five, so the pads held cylinders about 5 mm tighter (the
  gripper reading 0.45 against 0.52 holding push-v3's puck). A puck-sized
  cylinder on a box, 150 poses at 0.2-2 mm depth: C 3.69 points a pose, Warp
  1.0 before and 3.69 after. *Deleted on 4.1* (42e954a): Warp 4.1's convex
  collider clips to a polygon as C 4.1 does: C 4.1 clips flat-faced pairs
  (box, mesh, cylinder), margined or not, in one pass, and rotates only
  where that is unavailable; 150 poses 0.2-2 mm deep, counts agree 150/150.
- **Warp's GJK and EPA start as C's** (f91f974, 2bce0de, `warp_gjk`). A
  fallback to C's exact intersection test on shallow contacts, and the
  origin-on-face threshold in single precision; and MuJoCo 3.13's restore of a
  geom's size after the deep-capsule path (Warp 3.10 to 3.12 zeroed a
  cylinder's radius). A cylinder on a box 1-50 um deep, 150 poses: points 2.82
  to 3.72 (C 3.73), poses touching in C only 37 to 0; a capsule's axis 1-5 mm
  inside a cylinder: touching in C only 68 to 0. *Deleted on 4.1* (42e954a):
  C 4.1 removed the intersection test and Warp 4.1 stops GJK as C does; the
  shallow pairs it still drops are `warp_flush`'s (below).
- **Box-box as C 3.10's** (259405a, `warp_boxbox`). Five departures from
  `_boxbox` and `mjc_BoxBox` put back (axis choice in float32, edge-edge
  corners, incident corners, the closest corner kept, the 1% filter). Contact
  pairs on five tasks: box-box rows with a different point count 21 of 35 to 0
  of 35, depth gap 8.7e-4 to 3.1e-7 m; bin-picking-v3 median steps to success
  173 to 116 (Meta-World 118), return -17.5% to -0.2%; at `973aff4` 118 and
  117 steps, -0.7%. *Deleted on 4.1* (ceb092d): Warp 4.1's box-box collider
  follows C 4.1's (tests/test_warp_boxbox.py, no patch).
- **The 1 mm gripper margins kept** (50d097d, 807ec35, `warp_margins`).
  Zeroing them was the largest remaining source of gaps. Zeroed to kept, 256
  episodes: dial-turn-v3 median steps to success 101 to 72 (Meta-World 72),
  hammer-v3 -10.3% to +0.2%, coffee-push-v3 +39.4% to -5.1%, peg-insert-side-v3
  success 252 to 253 (Meta-World 252), push-v3's held puck gripper reading
  0.504 to 0.524 (Meta-World 0.524). The push, pick-place, bin-picking and
  assembly rows of that commit mix margins with the GJK fix; the recheck
  measures each task once. At `973aff4`: dial-turn-v3 72 against 71 steps and
  -0.5%, hammer-v3 +0.7%, coffee-push-v3 -0.8% (not shown equal),
  peg-insert-side-v3 success 252 against 254 and +0.5%. *Deleted on 4.1*
  (8b5ccd0): Warp 4.1's put_model takes the margins.
- **Weld rows' reference acceleration** (efdf092, `warp_weld`). C 3.10
  subtracts Jdot v from a weld row's reference acceleration, with the state's
  own body velocities. Warp 3.10 read the previous substep's (its
  `make_constraint` runs before `com_vel`) and negated all four components of
  a quaternion derivative where C conjugates it (fixed upstream in Warp 3.12).
  `tools/stage_diff.py`: weld rows departed from C's in all 50 tasks, 4,308 of
  15,000 states; after, 17 (largest gap 5.8e-4; per task worst median 0.29 to
  0, max 15.9 to 5.8e-4). The hand ended the 50-step hand reset 1.5e-4 m from
  Meta-World's; after, 1.3e-7 to 1.9e-7, but push and reach (5.5e-6, the
  puck's quaternion) and window-close (6e-5, open). One step from Meta-World's
  states, largest hand gap reach 3.6e-5 to 3.1e-7, faucet-close 4.2e-4 to
  3.6e-7, window-close 2.8e-3 to 8.4e-4 (bob CPU,
  `docs/data/one-step-cpu-weld.jsonl`, `drift-cpu-weld.jsonl`). *Deleted on
  4.1* (0fa1916): Warp 4.1 gives C's weld rows upstream
  (tests/test_warp_weld.py, 5 of 5 without the patch).
- **Shallow overlaps of curved geoms** (4a50baf, b1a20d5, `warp_flush`;
  MuJoCo 4.1 only). Warp 4.1's float32 GJK on a cylinder or capsule can stall
  1 to 2.5 um from the origin and drop a pair C keeps. Where Warp is about to
  drop such a pair, the patch runs GJK and EPA again on both geoms grown by
  0.1 mm and keeps the pair, as one contact, if it overlaps by more than
  float32's rounding (4 ulp of its largest world coordinate). A cylinder
  1-50 um deep in a box: touching 141 to 150 of 150 poses (C 150). Faces at
  exactly zero clearance are left without a contact (C 4.1 keeps the
  button's against its housing, one a box, and not stick-push's thermos on
  the table); keeping them gave the button C's contacts but invented the
  thermos's (stick-push reset gap 1.6e-7 to 1.1e-3 m).
- **A cylinder's side edge** (`warp_cylinder_edge`; MuJoCo 4.1 only). Where
  a face meets a cylinder's side, C 4.1 clips the side line at the azimuth
  of the face's normal (cylinderEdge) and Warp 4.1 through its float32
  support vertex, which the EPA normal's tilt moves about 1 mm round the
  side. On coffee-push's grasp near the mug's rim, C's line falls outside
  the pad's face (one contact), Warp's inside (two), and the grasp held
  where C's slips: expert return 4,436 against Meta-World's 2,478 (256
  episodes). The patch gives Warp C's construction. Contact pairs that
  differed this way: coffee-push's and peg-unplug-side's pads and claws,
  stick-pull's claw, door-close's pad (contact pairs, checks.md). On 12
  paired coffee-push episodes the three where Meta-World's grasp slips now
  slip in the port (returns 532, 813, 603 against 486, 806, 597). Cap-down
  cylinders go through the face-face path and do not change
  (tests/test_warp_multiccd.py, tests/test_warp_cylinder_edge.py).
- **Fixed geometry at TF32** (c5fc753). On an L40S, `StaticGeoms.refresh`'s
  two float32 products ran in TF32 inside a vmapped reset: fixed geoms up to
  0.24 mm from Meta-World's in 33 of 50 tasks; after, at most 9e-8 m.
  door-close-v3 at steps 1 and 10 (random actions, 8 worlds): object gap
  2.2e-3 and 1.8e-2 before, 4.2e-7 and 4.1e-6 after. Expert outcome
  unchanged (64 of 64, return 4,458 against Meta-World's 4,455). Only a GPU
  shows it, so CPU CI cannot.

**Resets.**

- **Second reset on every task** (7389da3 disassemble; 1450358 handle-press
  and handle-pull; 48e34a8 handle-press-side, handle-pull-side, box-close;
  f5aadae door-lock and door-unlock; e52daf9, ea8aaab, 160c228, 0e87353).
  First-observation gap, largest over the draws, before to after:
  handle-press and handle-pull 5.27e-3 to 6.8e-4 (hand x, 4 episodes);
  door-lock and door-unlock 7.6e-3 to 1.3e-3 (16 draws), `init_tcp` 1.0e-2 to
  1.4e-3; disassemble-v3 1.5e-3 to 1.8e-4 (20 states), success 128 of 128 to
  120 of 128 (Meta-World 124), return standard deviation 445 to 1,013
  (Meta-World 894). box-close-v3 steps, then places the lid, as Meta-World
  (882688d): first observation max 9.4e-3 to 4.5e-3, joint velocities up to 1.7
  to 3.1e-2. Skipping the first call's settle, which changes no reset in C, cut
  64 resets from 5.37 to 3.54 s (handle-press-v3).

**Benchmarks and vector environments.**

- **MT50's task order** (5f9df4b): 37 of 50 positions differed from
  `ALL_V3_ENVIRONMENTS`, so one-hot ids differed.
- **An MT lane restarts on a task drawn at autoreset** (25546f7): it used to
  go back to its own episode's start. ML lanes keep theirs.
- **`ML1(seed=None)`** (edd5432): train and test shared all 50 goals; now 0 do.
- **sweep-into-v3's rejection loop** (5664c1d): measured from the fixed goal
  (0, 0.84) as Meta-World's is, not from the drawn goal; 29 of 100,000 draws
  were refused by Meta-World before, 0 after.
- **`info["final_obs"]`** (8c96b34): the observation that ended an episode, so
  a learner can bootstrap a truncated return.
- **One-lane `VectorEnv`** (d50ed49): `num_envs=1` could not trace.
- **A step that overflows Warp's buffers raises** (d7b8877; 96 slots a lane,
  25dccc8).
- **The oracle is Meta-World 3.1.2** (96509b9), not 3.0.0.

Per task, before and after: [checks.md](checks.md).

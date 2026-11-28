# Slab placement policy: proposal for the training environment

Status 2026-11-28. Where the RL work stands, what the training environment has to contain so a
policy survives the move to the robot, and in which order to build it. Written from the
discussion between the user, the Claude sessions working on `slab_env.py` / `slab_mjlab.py`, and
a Gemini review; the design below is what Claude and Gemini agreed on after three rounds.

## Agreed design in five lines

1. **Policy and stances**: one stance-conditioned continuous sweep policy (GPU, asymmetric
   critic) plus an outer stance switcher (critic value with walk cost and hysteresis, compared
   against a reach-table rule), which also runs inside training episodes with 10-15% random switches.
2. **Observation and noise**: slab offset, yaw (as sin/cos of 2 yaw), confidence, sweeps left;
   edge heights only for scenario 2. Noise level drawn per episode (0.5-3 cm, 1-8 deg) and reported
   by the confidence input, missed detections with confidence 0, error split into a fixed bias per
   stance plus per-step jitter.
3. **Executor**: sweeps cut by the `tools/sweep_reach.py` table, queried at the start point
   relative to the robot's true (perturbed) placement; drag force 12-22 N per episode; `press.py`
   verified on the real G1 before level B is trusted.
4. **Contacts**: a people-only bench test first (edge push-in force, fist drag on rails,
   wool-on-wool sliding, tilt friction); the simulated slab moves from 2 mm clearance per side to
   an exact fit calibrated by that test; a push-only GPU ablation decides whether drags stay.
5. **Termination and success**: an episode ends when `slab_policy.ready_to_press` holds for the
   OBSERVED pose (only with confidence above a minimum) or the slab is off; the reward uses the true
   outcome: seated, near edge up, or aligned and supported over the cavity within the tolerances
   `press.py` actually seats on the rig. Both success definitions are reported until the fit is fixed.

## Where we are

The policy picks one **sweep** per step: a start point, a heading and a length, carried out as
a push on the slab's side or a drag on its top (`slab_policy.sweep_from_action`). `press.py`
plans the arm motion for it (`press.plan_sweep`) and `deployment/policies/slab.py` runs the
loop on the robot: read slab pose, choose sweep, plan, sweep, repeat until ready to press.

Training environments:

| | `slab_env.py` (CPU, SB3 PPO) | `slab_mjlab.py` (GPU, mjlab + RSL-RL PPO) |
|---|---|---|
| Physics | Derck's soft slab and measured trays, MuJoCo 3.2.7 | the same model in MuJoCo Warp, 4096 worlds |
| Speed | ~225 sweeps/s on a genoa node | ~370 sweeps/s on one H100 |
| Hand | a force-limited 9 x 9 x 12 cm box | the same box |

Scores on the same 288 starts (72 per start case), most likely sweep, with
`slab_env.py evaluate` and `tools/sweep_check.py` (share of sweeps the arm planner can make in full):

| Policy | toward | along | diagonal | away | total | full sweeps |
|---|---|---|---|---|---|---|
| CPU `pinned-0303` (in `deployment/slab.json`) | 69 | 48 | 61 | 0 | **178** | 92% |
| GPU checkpoint 240 | 68 | 42 | 51 | 0 | 161 | 98% |
| GPU checkpoint 319 (final) | 66 | 44 | 45 | 0 | 155 | 98% |

No policy solves "away" starts from the single front stance. Later CPU checkpoints drift towards
drags the arms can only partly make (76% full sweeps for the last weights).

Sensitivity of `pinned-0303` (CPU env, most likely sweeps, the three solvable start kinds):

- **Camera noise** (96 starts): 0.4 cm / 1 deg 79 solved, 1.2 cm / 3 deg 70, 2.4 cm / 6 deg 64,
  4 cm / 10 deg 49; turned starts lose most. Target for perception: about 1 cm / 3 deg.
- **Hand friction** fixed at 0.3 to 1.4 changes nothing: drags work because the box sinks into the
  slab's top, not by friction.
- **Force limits** down to 15 N push and 15 N press cost nothing. With the slab across the cavity,
  pushing the hand 5 cm into its top takes only about 13 N, because the slab bends.
- **Sweeps needed**: of 96 solvable starts, 32 are done within 4 sweeps, 54 within 6, 79 within 10.
- **Fit**: `flexible_slab.py` makes the slab 4 mm smaller than the cavity (2 mm per side); the
  real slab matches the cavity exactly, so the simulation lets the slab drop in where the real one
  may stay on the rails.

## Two scenarios

1. **Near the tray**: the slab lies on or beside the target tray (today's `slab_env` starts).
2. **On the second tray**: the second tray is already filled with a seated slab; the new slab
   lies on top of it and must be slid across onto the first tray. No lifting out of a cavity.
   From the far long side the hand reaches about 30 cm into the block, so one push leaves the
   slab overhanging cavity 1 by only 15-20 cm, still out of reach from the front. The sequence
   likely needs the end stances and pushes that turn the slab about alternating ends. A planner
   check that such a sequence exists comes before any training.

## The pipeline and its gaps

```
depth / lidar -> perception -> slab pose, tray pose -> policy -> sweep -> arm planner -> arm_sdk -> slab moves
                 (error model)                                    (feasibility)  (compliance, sway, fist)
```

Principle: train the policy against the interfaces it has on the robot. Its input is whatever the
perception module delivers, with that module's errors; its output goes into the real executor,
with the executor's limits. Everything in between is modelled by error and feasibility models
fitted to real data, not by simulating the camera or the whole robot during training.

| Gap | Today in training | On the robot |
|---|---|---|
| Slab pose | true pose + 4 mm / 1 deg Gaussian noise, every step | nothing writes `slab_pose.json` yet; head RealSense with limited view, arms occlude the tray |
| Robot placement | exact stance | placed by hand or walked there, cm-level error; balance controller sways the pelvis while leaning |
| Sweep execution | box follows any reachable path exactly | arm planner may cut it short; kp 60 arm gives under load; closed fist, forearm can hit rails |
| Drag force | up to 30 N down | `press.run_sweep` abandons a sweep at 20 N on the way down |
| Friction | timber 0.4-0.9, hand 0.6-1.4, randomised | unmeasured; slab-on-slab (scenario 2) unknown |

## What goes into the training environment

**Executor**
- **Arm feasibility cut-off** (table builder done, not yet used in training): `tools/sweep_reach.py` plans the
  longest sweep with `press.plan_sweep` for a grid of the policy's front-stance actions (26 start
  positions across x 9 depths x 24 headings x push/drag) and stores the length covered.
  Training cuts each sweep there; sweeps the planner cannot start do nothing. With placement
  error, the table is queried at the start point relative to the robot's true placement; on the
  robot the real planner decides (deployment retries other sweeps when it cannot plan). A margin
  only if level B shows misses. `slab_mjlab.py
  --arm-reach` uses it; `slab_policy.sweep_limit` will apply the same table (minimum over
  neighbouring cells) in `slab_env`, `sweep_check`, viz and on the robot.
- **Drag force** randomised per episode, about 12-22 N, never above what the robot applies.
- **Later, a hand proxy closer to the robot**: the closed-fist collision shape plus the forearm,
  driven through a spring matching the arm's end-point stiffness at kp 60, with speed limits and
  lag, instead of a box on a perfect path.

**Observation** (actor; the critic keeps the true state)
- Slab offset and yaw relative to the cavity, a confidence or "not seen" flag, sweeps left.
- No last-sweep history for now: friction does not change the outcome in this model, so there
  is nothing to adapt to. Revisit after the bench test and the push-only ablation. New input
  layouts are added alongside the old one; `slab_policy.decide` picks the layout from the policy's
  input size, so the current 5-number policies keep working.
- Pose errors from an **error model**, later fitted to the perception module: a noise level drawn
  per episode (0.5-3 cm, 1-8 deg) that the confidence input reports, missed detections with
  confidence 0, and a fixed bias per stance (registration, placement) on top of per-step jitter.
- Edge heights relative to the rim only with scenario 2, where the slab hangs from the filled
  tray over the empty cavity. In scenario 1 the failures are slabs still on top when the sweeps
  run out, which heights do not fix.
- Not a full height grid: perception is a separate module, and a pose plus confidence is a
  cleaner contract than a stitched, field-of-view-masked grid.

**Placement**
- Randomise the robot's true pose against the tray (about +-5 cm, +-5 deg); plan and observe in
  the estimated frame, execute in the true one; add pelvis sway during the lean.

**Stances (scenario 2)**
- One continuous policy conditioned on the stance (one-hot), not a discrete "walk" action
  inside PPO (RSL-RL's PPO is continuous only).
- An outer layer picks the stance: walk when another stance's critic value exceeds the current
  one's by more than the cost of walking, with hysteresis. The same switcher runs inside training
  episodes with 10-15% random switches and the walk cost charged, so the critic learns values
  under the switching it will see on the robot (purely random teleports would blur them). A rule
  on the reach tables (stand where the slab's trailing edge is reachable) is the baseline; if it
  does as well, ship the rule. A person can reposition the robot if walking is not ready.
- Walking is a jump to the new stance plus placement error and a time cost, not simulated legs.
- Reach tables for each stance (`tools/sweep_reach.py`, generalised).
- Curriculum: start from scenario 1 starts, move starts gradually onto the second tray. Leave
  "away" starts out of the scenario 1 mix until stances exist.

**Termination and goal**
- End an episode when `slab_policy.ready_to_press` holds for the observed, noisy pose (and the
  confidence is above a minimum), exactly as the robot decides to stop sweeping; reward by the
  true outcome. Over- and under-sweeping under noise is then part of training and evaluation.
- Success: seated, near edge up, or aligned and supported over the cavity within the tolerances
  `press.py` seats on the rig. With an exact fit the slab may no longer drop in by itself, so both
  definitions are reported until the fit is calibrated.
- Later: make "press at a point" an action and reward the final fill measured by the same touch
  heights the robot records, which is the judged quantity.

## Fidelity levels

| Level | Use | Contents |
|---|---|---|
| A | train (GPU, `slab_mjlab.py`) | soft slab, executor cut-off and force limits, perception error model, placement error, stances |
| B | validate, fine-tune | full G1 running `press.py` trajectories through PD actuators against the same soft slab |
| C | robot | same perception and executor code |

Choose policies by their level B score, not level A.

## Biggest risk: contact physics

- **Drags may only work in simulation.** Dragging a 1.5 kg slab across timber with 12-22 N
  down needs the hand to grip about 1.7-2.3 times better than the slab grips the rails. In
  simulation the box sinks 3 cm into the soft pads and can catch on the dent; a real fist may
  slip across the wool instead. No simulation has yet run a drag with the real arm against a slab.
- **Wool on wool** (scenario 2) may grip too hard to slide, or pull the seated slab out with it.
- **Fit** (confirmed): the simulated slab has 2 mm clearance per side, the real one fits
  exactly, so it may stay on the rails where the simulation lets it drop in. Move to zero
  clearance or a small interference with compliant slab-rail contact, calibrated by the measured
  push-in force. Until then "near edge up" successes are not trustworthy.

In this order:
1. **Bench test, by hand, first and in parallel with everything else**: force to push a flush or
   proud edge past the rail into the cavity; does a fist drag at 15-22 N move the slab on the rails
   or slip; does wool slide on wool without dislodging the slab below (gates all scenario 2 work);
   tilt-test friction (timber, wool on wool, fist on wool).
2. **Fix the fit** in the slab model with that push-in force.
3. **Push-only ablation** in `slab_mjlab.py`: if side pushes alone solve scenario 1, drop drags,
   the move least likely to transfer; drags stay only if the bench test shows a fist dents and
   carries the slab.
3. Free-air runs of `press.py` calibrate / sweep on the robot, to confirm the force and tracking
   limits that training assumes.

## Data to collect on the robot

- Perception error: the slab at 20-30 poses measured by tape, recorded with the estimator.
- Arm tracking and end-point stiffness: free-air sweeps, and pushing against a scale.
- Friction tilt tests (timber, wool on wool, fist on wool).
- Repeatability of walking to a stance.

## Interface for perception (robot-side teammate)

Per observation, an extension of `slab_pose.json`:

| Field | |
|---|---|
| tray pose in the robot frame | after every walk; the lidar is suited to this |
| slab pose relative to each tray's cavity | along, across, yaw |
| confidence / not seen | |
| edge heights relative to the rim | scenario 2 |
| timestamp | already in the file |

Plus the known-pose recordings above, from which the error model for training is fitted.

## Ownership

- `slab_env.py`, `slab_policy.py`, `deployment/policies/slab.py`: observation layouts,
  `sweep_limit`, force range (the slab_env session).
- `slab_mjlab.py`, `tools/sweep_reach.py` and its tables, GPU training, scenario 2 feasibility
  check (the slab_mjlab session).
- Perception and its error data: robot-side teammate.
- Fallback demo (press step without sweeps): fourth team member.

## Next steps

1. Bench test and friction measurements (people), now.
2. Finish the front-stance reach table; commit it next to `slab_policy.py`.
3. GPU runs: with the cut-off and 12-22 N drags; push-only ablation; without "away" starts;
   episodes ended by `ready_to_press` on the observed pose; noise model with confidence.
4. Exact-fit slab once the push-in force is measured; rerun the comparison.
5. `press.py` calibrate and free-air sweeps on the robot before level B results are trusted.
6. Scenario 2: feasibility check of a push sequence across stances, then stance reach tables,
   filled second tray in the scene, stance-conditioned training with the outer stance switcher.
7. Combined G1 + soft slab scene (level B) for validation and recordings.

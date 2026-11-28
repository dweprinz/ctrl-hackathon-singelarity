# G1 hardware handoff

Jakob owns the SDK adapter, joint and camera calibration, and Rerun logging. The first interface to exercise is the [right-hand press policy](../policies/README.md). The command-line runner prints named joint targets for offline replay.

The simulated start has a fixed pelvis, waist yaw +π/2 and waist pitch +0.35 rad. The right hand starts above a level tray with the slab already seated. Left arm and hand poses stay fixed. Calibrate the robot-to-tray transform and the ready pose on the physical rig before using a recorded motion. The hardware adapter needs to own balance, joint limits, tracking, contact limits and stopping on stale observations.

For a comparable first trial, record timestamps, requested and measured indentation, measured and commanded arm angles, and the release in Rerun. The policy uses the deepest local indentation under the right hand relative to the unloaded top surface. In sim this comes directly from the pad joints. Measuring it on hardware, including during hand occlusion, is an open calibration task. Replay sensor observations through the policy offline before closing that loop.

For context, ASAP collected paired simulated and physical G1 trajectories to measure and correct tracking mismatch in whole-body skills. For our press, compare a matched joint trajectory first, then measure indentation error and recovery with the same slab. [ASAP paper](https://arxiv.org/abs/2502.01143)

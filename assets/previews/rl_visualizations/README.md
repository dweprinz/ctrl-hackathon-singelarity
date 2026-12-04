# Unitree G1 Deformable Insulation — RL Policy Visualizations

Live 50 Hz closed-loop rollouts of trained PPO neural-network policies (`96D obs -> 256x256 tanh MLP -> 19D action: 17 upper-body joints + 2x Inspire RH56 hands`) on MuJoCo 4.0.1 3D deformable rockwool insulation:

- **`06_REAL_RL_lab_2x2.mp4`** — 2×2 synchronized rollout of 4 trained PPO policies:
  - **Top-Left:** `dr350_press_best.npz` — `4,012,800` steps (`ep_rew = +229.3`, domain-randomized bimanual press-in)
  - **Top-Right:** `v3_wipe_honest_best.npz` — `594,000` steps (`ep_rew = +112.8`, outward ironing/wipe, macro view)
  - **Bottom-Left:** `slablab_pull/best.npz` — `610,200` steps (`ep_rew = +98.2`, bimanual pull on full-height `116 mm` batt)
  - **Bottom-Right:** `half_press_s2_best.npz` — `830,720` steps (`ep_rew = +101.0`, bimanual press-in, top-down view)

- **`06a_RL_dr350_press.mp4`** — Solo closed-loop rollout of `dr350_press_best.npz` (`4,012,800` steps across `18,336` domain-randomized worlds, `ep_rew = +229.3`, `0.0 N` tray collision) — the exact checkpoint wired into `deployment/policies/slab_joint.py` for real Unitree G1 `arm_sdk` deployment (`0.32 ms/tick`).

- **`09_RL_fleet_training_wall.mp4`** — Parallel RL fleet visualization starting on a single Unitree G1 (`dr350_press_best.npz`) and smoothly zooming out to 16 simultaneous closed-loop 50 Hz rollouts across randomized deformable rockwool offsets and trained PPO policies.

- **`13_RL_learning_progression_1x3.mp4`** — 1×3 side-by-side RL learning progression from the exact same initial slab pose (`across = +1.5 cm, along = -1.0 cm, yaw = +2.5°`):
  - **Left:** Untrained random policy — `0` steps (final slab top `+2.2 cm` above rim)
  - **Middle:** `half_press_best.npz` — `753,280` steps, `ep_rew = +46.1` (early press-in, final slab top `+1.2 cm`)
  - **Right:** `dr350_press_best.npz` — `4,012,800` steps, `ep_rew = +229.3` (converged domain-randomized press-in, final slab top `-0.3 cm`)

- **`14_RL_ego_head_pov.mp4`** — Simulated visor-level ego-centric POV camera in MuJoCo 4.0.1 looking down at the Unitree G1's Inspire RH56 hands during a live 50 Hz closed-loop rollout of `dr350_press_best.npz` (`4,012,800` steps). *(Note: this is a simulated MuJoCo camera placed in front of the robot's visor for visualization, not a real hardware RGB feed.)*

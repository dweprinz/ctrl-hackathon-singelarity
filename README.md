# Singelarity · Insulate the Wall

Unitree G1 RL policy, arm planner, and calibrated MuJoCo physics for fitting deformable insulation into measured timber trays.

| Path | What lives here |
| --- | --- |
| [slab_policy.py](slab_policy.py) | Shared policy contract (tray frame, reach region, sweep mapping, numpy-only `.npz` inference) |
| [slab_env.py](slab_env.py) & [slab_mjlab.py](slab_mjlab.py) | CPU (SB3) and 4,096-world GPU (mjlab / RSL-RL PPO) sweep training environments |
| [press.py](press.py) & [g1_arms.py](g1_arms.py) | G1 arm IK, collision-checked sweep/press planner |
| [deployment/](deployment/) | Unitree G1 SDK2 runner (`run_policy.py`), camera/Rerun logging, and `deployment/policies/slab.py` |
| [sim/](sim/) | Calibrated MuJoCo tray scene, `biaxial` flexible slab, seam-pull fixture, and material benchmarks |
| [tools/](tools/) | Reach maps, `sweep_reach.py`, `sweep_check.py`, fake G1 DDS, and asset/mesh tools |
| [viz/](viz/) | Rerun MuJoCo visualizer (`mjrr.py`, `slab_episode.py`, `replay_press.py`) |
| [assets/](assets/) | Measured `dimensions.json`, tray/slab meshes & textures, rig captures |
| [notes/](notes/) | [RL policy proposal](notes/rl_policy_proposal.md), [G1 sim-to-real notes](notes/g1-sim2real.md), and reach maps |

## Quick start (macOS)

```bash
uv venv --python 3.12
uv pip install -r sim/requirements.txt

# Verify slab calibration and seam-pull physics
.venv/bin/python -m sim.check_slab --slab-model biaxial
.venv/bin/python -m sim.seam_physics

# Evaluate Juell's sweep policy in MuJoCo
.venv/bin/python slab_env.py evaluate --episodes 12 --policy runs/slab_ppo/pinned-0303.zip
```

See [sim/README.md](sim/README.md) for the MuJoCo physics and calibration checks, [notes/rl_policy_proposal.md](notes/rl_policy_proposal.md) for the RL architecture, and [deployment/README.md](deployment/README.md) for running on the G1.

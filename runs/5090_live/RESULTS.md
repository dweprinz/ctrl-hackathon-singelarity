# RL Policy Results (`derck/generate-mesh`)

Calibrated physics used across all runs below:
- **Deformable slab:** `biaxial-firm` (`sim/flexible_slab.py`, 3-lane widthwise bending, 9 localized pads/section, 7° hinge / 22 mm pad stops, `WIDTH_FACTOR = 0.3`).
- **Timber friction:** $\mu_s = 1.38$ (measured 54° tilt test on the 121 cm × 5 cm long rail), randomized in `[1.10, 1.65]` during training.
- **Observation / Reward (v2):** 12-dim history (`--with-history`), `--ready-reward` (+3.5 terminal success when aligned in `ready_to_press`), `--horizon 14`, `--no-away`, `--arm-reach assets/sweep_reach_front.npz`.

## 1. Level B Full-G1 Suite (`sim/level_b_eval.py`)
Single MuJoCo world with PD-controlled Unitree G1 + Inspire hands physically pushing the `biaxial-firm` batt ($\mu_s = 1.38$), followed by G1 finishing press pass (`press.run_pass`, `35 N`):

### `v2_single_ready_iter50.npz` — **6 / 6 (100%) aligned + seated**
| Case | Start (`along, across, yaw`) | Aligned + Pressed | Sweeps | Aborts | Final Pose & Seated Depth |
|---|---|---|---:|---:|---|
| `toward_1` | `+8, -9 cm, +5°` | **Yes** | 3 | 0 | `(-0.2, -0.7) cm, +0.2°`, `z=+4.1 cm` |
| `toward_2` | `-6, -10 cm, -4°` | **Yes** | 4 | 0 | `(+0.2, -0.7) cm, -0.2°`, `z=+4.1 cm` |
| `diagonal_1` | `+4, -5 cm, +14°` | **Yes** | 5 | 0 | `(-0.2, -0.7) cm, +0.2°`, `z=+4.1 cm` |
| `diagonal_2` | `-4, -4 cm, -14°` | **Yes** | 5 | 1 (recovered) | `(-1.0, -0.1) cm, +0.4°`, `z=+4.6 cm` |
| `along_1` | `+12, -3 cm, +3°` | **Yes** | 5 | 0 | `(-0.2, -0.7) cm, +0.2°`, `z=+4.1 cm` |
| `along_2` | `-12, -3 cm, -3°` | **Yes** | 5 | 0 | `(+0.2, -0.7) cm, -0.2°`, `z=+4.1 cm` |

*(Compare: `v2_bi_ready_iter75.npz` scored `2/6` on Level B due to wrist-torque aborts; `v2_single_ready_iter25.npz` scored `4/6`.)*

## 2. CPU `slab_env.py` Benchmark (30 unseen trials, `seed=200..209`)
| Policy | Overall | `toward` | `diagonal` | `along` | Notes |
|---|---:|---:|---:|---:|---|
| `v4_g1_safe_warm_iter100.npz` | **26/30 (87%)** | **10/10 (100%)** | **10/10 (100%)** | 6/10 (60%) | `≤ 18 cm` G1-safe; 5/6 Level B (with `BACK_OFF`) |
| `v4_g1_safe_tight_iter125.npz` | **25/30 (83%)** | **10/10 (100%)** | **10/10 (100%)** | 5/10 (50%) | **New #1 Deployment Winner: 6/6 (100%) Level B** with `BACK_OFF` (`2–3` sweeps toward/diag) |
| `v3_single_tight_pull_iter125.npz` | **26/30 (87%)** | **10/10 (100%)** | 9/10 (90%) | **7/10 (70%)** | Pull-back specialist (`--pull-back`) |
| `v2_single_ready_iter75.npz` | 25/30 (83%) | **10/10 (100%)** | **10/10 (100%)** | 5/10 (50%) | 5/6 Level B with `BACK_OFF` (6/6 prior) |
| `v2_single_ready_iter50.npz` | 22/30 (73%) | **10/10 (100%)** | 7/10 (70%) | 5/10 (50%) | **18/18 (100%) Level B** across $\mu \in \{1.15, 1.38, 1.60\}$ |
| `v2_bi_ready_iter100.npz` | 22/30 (73%) | 9/10 (90%) | 9/10 (90%) | 4/10 (40%) | 11% bimanual |
| `v2_s2_seam_iter50.npz` (Scenario 2, 10 trials) | **4/10 (40%)** | — | — | — | `--filled-tray --stance any --bimanual` (68% bimanual) |
| `s1_iter100.npz` (v1 baseline, 18 trials) | 12/18 (67%) | 6/6 (100%) | 3/6 (50%) | 3/6 (50%) | horizon 10, no `--ready-reward` |

## 3. Level B Friction Robustness (`v2_single_ready_iter50.npz`, 6 starts × 3 frictions = **18/18 = 100%**)
- **$\mu_s = 1.15$ (low):** 6/6 (100%) aligned (`5/6` zero-abort, 3–6 sweeps)
- **$\mu_s = 1.38$ (measured rig):** 6/6 (100%) aligned (`5/6` zero-abort, 3–5 sweeps)
- **$\mu_s = 1.60$ (high):** 6/6 (100%) aligned (`5/6` zero-abort, 2–5 sweeps)

## 3. Live RTX 5090 Training Trajectories (in progress, detached `nohup`)
- **`v2_single_ready`** (`63012742`): **84.9% GPU success at iter 61/200** (`79.8%` `ready_to_press`)
- **`v2_bimanual_ready_cont`** (`63016470`): **84.1% GPU success at iter 88/200** (`79.7%` `ready_to_press`)
- **`v2_s2_seam_ready`** (`63016466`, Scenario 2 `--filled-tray --stance any --bimanual`): **37.3% GPU success at iter 24/125** (`52.0%` bimanual)

## 4. Reproduce Locally
```bash
# Run the 6-start full-G1 Level B suite
.venv/bin/python -m sim.level_b_eval --policy runs/5090_live/v2_single_ready_iter50.npz --suite --sweeps 10

# Record a single Level B episode to Rerun (0.39.0)
.venv/bin/python -m sim.level_b_eval --policy runs/5090_live/v2_single_ready_iter50.npz \
  --along-cm 12.0 --across-cm -3.0 --yaw-deg 3.0 --out runs/rerun/level-b-v2-single50-along.rrd
.venv/bin/rerun runs/rerun/level-b-v2-single50-along.rrd
```

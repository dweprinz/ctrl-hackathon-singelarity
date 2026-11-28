# MuJoCo Simulation & Slab Calibration

Measured two-tray scene, calibrated deformable insulation slab (`sim/flexible_slab.py`), and adjacent filled-tray seam-pull physics used by `slab_env.py` and `slab_mjlab.py`.

Run all commands from the repository root.

## Measured tray scene

```bash
.venv/bin/mjpython -m sim.panel_scene
.venv/bin/python -m sim.panel_scene --headless
```

| Measurement | Value |
| --- | --- |
| Tray outer length × width | 131 × 61.75 cm |
| Cavity length × width | 121 × 51.75 cm |
| Rim width | 5 cm |
| Cavity depth / total depth | 11.6 cm / 12.8 cm |
| Rim height above floor | 79.8 cm |
| Slab mass (mean of two weighed batts) | 1.4775 kg (1.440 / 1.515 kg) |

Meshes, textures, and dimensions live in [assets/panels/](../assets/panels/).

## Slab calibration checks

- **Overhang & bottle dent:**
  ```bash
  .venv/bin/python -m sim.check_slab --slab-model biaxial
  .venv/bin/python -m sim.slab_dent
  ```
  Measured lengthwise overhang drops: `3.5 / 7 / 15 cm` at `30 / 40 / 50 cm`; 500 g center bottle indentation: `~2 cm`.
  [Localized corner dent comparison](../assets/previews/slab-dent-comparison.mp4).

- **Halfway-across-seam sag & drag benchmark:**
  ```bash
  .venv/bin/python -m sim.seam_physics
  .venv/bin/python -m sim.seam_pull
  .venv/bin/mjpython -m sim.seam_pull --watch pull
  ```
  Uses the `biaxial` slab model (3-lane widthwise bending hinges + 9 localized surface pads/section with 0.35 s relaxation) and two adjacent level trays with one batt already installed flush. Provisional sliding friction defaults: `1.4` (wood) and `0.8` (batt-on-batt).

## G1 arm reach diagnostic

```bash
.venv/bin/mjpython -m sim.reach_demo
.venv/bin/python -m sim.reach_demo --headless
```

Loads the organizers' `insulate-the-wall/inspire-hand-dfq` model automatically if checked out next to this repo (or pass `--model-dir`).

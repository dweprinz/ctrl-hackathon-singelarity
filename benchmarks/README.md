# Full-G1 Evaluation Benchmarks (`benchmarks/`)

Unified, deterministic evaluation harness for comparing insulation-batt policies in full-G1 MuJoCo simulation (elliptic friction cone `impratio=10`, firm 8 mm edge-give tray contacts `solref="0.012 1.0"` / `solimp="0.7 0.98 0.008 0.5 2"`, and default `--slab-model mix` (with firm 8 mm tray edge give), with `--slab-model mix` selectable for comparison) and running tape-marked tests on the physical Unitree G1 rig.

Every starting state is verified to keep `corner_overhang <= 10.0 cm` (`STAND_CLEAR`) for a `20 cm` pelvis standoff.

---

## 1. Two Benchmark Modes

### A. 5-Primitive Statistical Benchmark Suite (`--primitive-suite`)
Deterministic seeded generator (`seed=2026`, default `N=15` starts per category = **75 total starts**; supports `10–20` per category for 50–100 starts) so every policy is evaluated on the **exact same starts**:

| Category | What It Tests | Pose Bounds |
| --- | --- | --- |
| `P1_push_down` | Proud near-edge & wedging-trap insertion (none trivially self-seat on gravity) | `along ∈ [-1, +1] cm`, `across ∈ [-3.0, -0.8] cm`, `yaw ∈ [-2°, +2°]` |
| `P2_pull` | Back-pull over timber friction + 2–3 flat halfway-bridge starts | `along ∈ [-2, +2] cm`, `across ∈ [+2.5, +12.0] ∪ [+24, +28] cm`, `yaw ∈ [-3°, +3°]` |
| `P3_turn_align` | CW & CCW yaw turning on rails without crooked jams | `along ∈ [-3, +3] cm`, `across ∈ [-2.5, +2.5] cm`, `|yaw| ∈ [5°, 16°]` |
| `P4_turn_and_push` | Combined yaw skew + near-shifted front push | `along ∈ [-4, +4] cm`, `across ∈ [-8.5, -3.0] cm`, `|yaw| ∈ [6°, 15°]` |
| `P5_turn_pull_push` | Full 3-DOF compound starts across all 4 `(along, yaw)` quadrants | `|along| ∈ [2, 8] cm`, `across ∈ [+3, +10] cm`, `|yaw| ∈ [6°, 15°]` |

### B. 21-Setting Real-Rig Curriculum (`S01`–`S21`, Groups `A`–`G`)
Named diagnostic tape-mark settings mirroring physical Unitree G1 rig tests (including `S16` human demo `booth_24`, `S19` high-`mu`, `S20` Scenario 2 seam, and `S21` flat halfway-bridge).

---

## 2. Quickstart Commands

### Inspect the 5 Primitive Categories & Sample Poses
```bash
.venv/bin/python -m benchmarks.runner --list-primitives
```

### Run a Single Policy on the 5-Primitive Suite (75 starts)
```bash
.venv/bin/python -m benchmarks.runner \
    --policy runs/5090_live/v3_single_tight_pull_iter125.npz \
    --primitive-suite --per-category 15 \
    --router heuristic --with-primitives \
    --face back --sweep-contact -0.02 --press-force 20.0
```

### Head-to-Head Multi-Policy Comparison Matrix
Pass 2+ policies to `--policies` to evaluate all of them on the exact same starts and print a side-by-side Markdown comparison matrix + JSON report:
```bash
.venv/bin/python -m benchmarks.runner \
    --policies \
      runs/5090_live/v3_single_tight_pull_iter125.npz \
      runs/5090_live/v4_g1_safe_tight_iter125.npz \
    --primitive-suite --per-category 15 \
    --router heuristic --with-primitives \
    --face back --sweep-contact -0.02 --press-force 20.0 \
    --out-json runs/head_to_head.json
```

### Run a Subset of Primitives or Named Rig Settings
```bash
# Subset of primitive categories
.venv/bin/python -m benchmarks.runner \
    --policy runs/5090_live/v3_single_tight_pull_iter125.npz \
    --primitives P1,P2 --per-category 10 --router heuristic --with-primitives

# Named rig-card settings (with optional Rerun .rrd recordings)
.venv/bin/python -m benchmarks.runner \
    --policy runs/5090_live/v3_single_tight_pull_iter125.npz \
    --settings S01,S02,S04,S07,S11,S16,S21 \
    --router heuristic --with-primitives \
    --record-dir runs/replays
```

---

## 3. Physical Unitree G1 Rig Testing (`--rig-card`)
Print the tape-mark placement card for the physical G1 rig (standoff `20 cm`, sign convention: `+along` = robot's right, `+across` = away from robot, `+yaw` = CCW from above):
```bash
.venv/bin/python -m benchmarks.runner --rig-card
```

*(Note: `python -m sim.eval_curriculum` remains supported as a thin compatibility wrapper around `benchmarks.runner`.)*

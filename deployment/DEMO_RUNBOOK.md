# Unitree G1 Live Demo Runbook (Final 4–5 Hours)

Copy-paste-ready hardware checklist, progressive rig graduation, 3-Act judge script, and instant fallbacks. Run commands from the repo root unless noted (`cd deployment` for `run_policy.py`).

---

## 1. Pre-Flight Safety Checklist

Run every check before passing `--send` or `--robot`:

1. **Verify `deployment/slab.json` wrist-safe 20 N config (0.0 N finger/thumb load):**
   ```bash
   cat deployment/slab.json
   ```
   Confirm `"press"` includes:
   ```json
   "--face", "back", "--sweep-contact", "-0.02", "--force", "20.0"
   ```
   - `--face back --sweep-contact -0.02` uses the underside of the wrist with closed fists (`0.0 N` finger/thumb load).
   - Confirm `"standoff": "0.20"` and `"lean-deg": "12"` match the floor tape mark.

2. **Verify OpenAI Decisions API key (`gpt-6-luna`):**
   ```bash
   test -n "${OPENAI_API_KEY:-}" -o -s ~/.config/openai/api_key && echo "API KEY OK" || echo "MISSING API KEY (will fall back to heuristic)"
   ```
   If missing:
   ```bash
   export OPENAI_API_KEY="sk-..."
   # or persist for all terminals:
   mkdir -p ~/.config/openai && printf '%s\n' "$OPENAI_API_KEY" > ~/.config/openai/api_key && chmod 600 ~/.config/openai/api_key
   ```

3. **Physical clearance & network:**
   - Keep **0.75 m clear** on both sides of the G1 (T-pose arm transit clears the tray).
   - Stand robot centered on the **20 cm standoff** tape mark facing tray 1 (`+y` into tray, `+x` robot's right).
   - Check link to robot PC2: `ping -c 2 192.168.123.164` and read-only state:
     ```bash
     .venv/bin/python press.py state --robot <iface>
     ```

4. **Emergency Stop Semantics (memorize before running):**
   - **`Ctrl-C` ONCE**: Safe stop — arms halt current sweep, **retreat along the exact transit path**, and hand control back cleanly.
   - **`Ctrl-C` TWICE**: **Immediate release** where the arms are (blend weight ramps to 0; built-in controller swings arms home — **unsafe over the tray**, use only for true emergency/hardware jam).
   - Also auto-retreats safely if no fresh `deployment/logs/slab_pose.json` arrives within `pose_timeout` (60 s).

5. **Launch the Judges' Monitor HUD (separate terminal):**
   ```bash
   # Preview mode (no robot needed):
   .venv/bin/python tools/live_demo_hud.py --demo-sim

   # Live mode (reads deployment/logs/slab_pose.json + optional router log):
   .venv/bin/python tools/live_demo_hud.py --pose-file deployment/logs/slab_pose.json --router-log deployment/logs/slab_run.log
   ```

---

## 2. Progressive Real-Robot Graduation Sequence

Print the 20-setting rig tape reference card anytime:
```bash
.venv/bin/python -m sim.eval_curriculum --rig-card
```

### Step 0 — Empty-Tray Kinematics Sanity (No Batt)
```bash
.venv/bin/python press.py ready --robot <iface> --face back --sweep-contact -0.02
.venv/bin/python press.py touch 0.3 --robot <iface> --face back --sweep-contact -0.02
```
Verify the wrist hovers squarely over the near inner rail without touching wood.

### Step 1 — `S01` Pure 20 N Press Sanity Check
- **Tape mark `S01` (`A_press_center`)**: `along = 0.0 cm`, `across = 0.0 cm`, `yaw = 0.0°` (batt centered over cavity, flush on rails).
- **Command:**
  ```bash
  .venv/bin/python press.py pass --robot <iface> --face back --sweep-contact -0.02 --force 20.0
  ```
- **Pass gate**: Clean 20 N seat, zero finger/thumb contact, arms retreat cleanly via T-pose.

### Step 2 — Closed-Loop Policy Graduation (`S07 → S02 → S11 → S04`)
Start the closed-loop stack (tee stdout to `deployment/logs/slab_run.log` so the HUD shows live `gpt-6-luna` decisions):
```bash
cd deployment
uv run --with mujoco run_policy.py --policy slab --iface <iface> --send 2>&1 | tee logs/slab_run.log
```
*(Without live vision, inject a pose manually from another terminal: `.venv/bin/python slab_policy.py pose <along_cm> <across_cm> <yaw_deg>`.)*

Run in this exact order, verifying clean convergence into the tight ready window (`|along| <= 1.0 cm`, `across in [-2.5, +0.5] cm`, `|yaw| <= 2.0°`) before advancing:

| Order | Setting | Tape Mark `(along, across, yaw)` | What It Verifies |
| :--- | :--- | :--- | :--- |
| **2a** | **`S07`** (`C_push_5cm`) | `(0.0 cm, -5.0 cm, 0.0°)` | Pure near push (`-5 cm`, near edge flush with outer near rail) |
| **2b** | **`S02`** (`A_wedge_trap`) | `(0.0 cm, -3.0 cm, 0.0°)` | Diagonal-wedging trap (`-3 cm`): `booth_29` guard fires symmetric `square_push` before 20 N press |
| **2c** | **`S11`** (`D_yaw_ccw_11`) | `(0.0 cm, -1.5 cm, -11.0°)` | Crooked yaw (`-11°`): `booth_31` guard fires bimanual `couple_turn_ccw` before pushing |
| **2d** | **`S04`** (`B_pull_3cm`) | `(0.0 cm, +3.0 cm, 0.0°)` | Back pull (`+3 cm` onto far rail): `pull_back` specialist RL policy drags batt into ready window |

---

## 3. 3-Act Live Judge Demo Script

Keep the judges' monitor running `tools/live_demo_hud.py` next to the rig so every pose, skill route, confidence score, and guard badge is visible live.

### Act 1 — Wedge-Trap Safe 20 N Seating (`S02`)
- **Setup**: Place batt on tape mark **`S02`** (`0.0 cm, -3.0 cm, 0.0°` — 3 cm toward the robot, classic diagonal-wedging trap).
- **What happens**:
  - HUD flashes **`booth_29` NEAR-RAIL BULGE GUARD** (`square_push` required).
  - Router blocks premature top-patting/pressing, executes symmetric two-hand **`square_push`** against the far wall.
  - Pose enters the tight ready window (`|along| <= 1.0 cm`, `across in [-2.5, +0.5] cm`, `|yaw| <= 2.0°`) → triggers **`finish_press`** with `--face back --sweep-contact -0.02 --force 20.0`.
- **Judge talking point**: *"Naive pressing at -3 cm wedges the batt diagonally or bulges the near rail (`booth_29`). Our wrist-underside 20 N press puts **0.0 N** on the Inspire fingers/thumbs while the guard squares the near edge first."*

### Act 2 — Crooked Batt + Live `gpt-6-luna` Decisions API + AMP Human-Demo Skill (`S11` / `S16`)
- **Setup**: Place batt on tape mark **`S11`** (`0.0 cm, -1.5 cm, -11.0°`) — or **`S16`** (`-4.5 cm, +3.6 cm, -10.0°`, exact `booth_24` kneeling human-demo match).
- **What happens**:
  - HUD flashes **`booth_31` CROOKED-DROP GUARD** (`|yaw| > 10°`).
  - Live **`gpt-6-luna`** Decisions API (`POST /v1/decisions`, `< 1.0 s`) outputs structured `next_skill`, `confidence`, `visual_hazard_prob`, and `alignment_quality`.
  - Dispatches human-demo-derived bimanual **`couple_turn_ccw`** to straighten yaw, then hands off to our AMP-trained RL alignment policy (`align_front` / `pull_back`) to hit the tight `1.0 cm / 2.0°` window, followed by 20 N `finish_press`.
- **Judge talking point**: *"Human demo failures (`booth_31`) showed dropping a >10° crooked batt jams the near rail. `gpt-6-luna` scores alignment and visual hazard in real time and sequences human-derived physical primitives with GPU-trained RL skills."*

### Act 3 — Mid-Run Perturbation & Live Re-Routing
- **Setup**: Start from `S07` or `S11`. After sweep 1 finishes and arms hover, **deliberately nudge the batt** while clear of the arms (e.g., twist to `~+12°` yaw or shove `+4 cm` back onto the far rail).
- **What happens**:
  - On the next fresh pose frame, the HUD immediately updates pose + re-triggers **`booth_31`** (if twisted) or switches from `align_front` to **`pull_back`** (if pushed back) or **`square_push`** (if left `-3 cm` near, avoiding `booth_29`).
  - `gpt-6-luna` re-routes mid-episode with zero human restart and finishes with a clean 20 N press.
- **Judge talking point**: *"Closed-loop re-routing adapts on the fly to human perturbations while hard geometric and visual-hazard overrides guarantee safe execution."*

---

## 4. Quick Fallback Commands

### A. Wi-Fi / API Drops → Switch Router to Deterministic `"heuristic"`
Note: `OpenAIDecisionsRouter` already auto-falls back to `HeuristicRouter` on any timeout (`> 1.0 s`) or network error. To eliminate even the 1 s timeout wait, switch `deployment/slab.json` to pure local heuristic:
```bash
.venv/bin/python -c '
import json, pathlib
p = pathlib.Path("deployment/slab.json")
cfg = json.loads(p.read_text())
cfg["router"] = "heuristic"
p.write_text(json.dumps(cfg, indent=2) + "\n")
print("router ->", cfg["router"])
'
```
To restore live `gpt-6-luna` Decisions API:
```bash
.venv/bin/python -c '
import json, pathlib
p = pathlib.Path("deployment/slab.json")
cfg = json.loads(p.read_text())
cfg["router"] = "decisions"
p.write_text(json.dumps(cfg, indent=2) + "\n")
print("router ->", cfg["router"])
'
```

### B. Swap Winning `v6` `.npz` Checkpoint into `deployment/slab.json`
Replace `runs/5090_live/<v6_winner>.npz` with the winning checkpoint path:
```bash
CKPT="runs/5090_live/<v6_winner>.npz"
test -f "$CKPT" && .venv/bin/python -c '
import json, pathlib, sys
ckpt = sys.argv[1]
p = pathlib.Path("deployment/slab.json")
cfg = json.loads(p.read_text())
cfg["policy"] = ckpt
cfg.setdefault("skills", {})["align_front"] = ckpt
cfg["skills"]["pull_back"] = ckpt
p.write_text(json.dumps(cfg, indent=2) + "\n")
print("swapped policy/align_front/pull_back ->", ckpt)
' "$CKPT"
```

### C. Instant Rollback to Verified Baseline Checkpoint
```bash
CKPT="runs/5090_live/v3_single_tight_pull_iter125.npz"
.venv/bin/python -c '
import json, pathlib, sys
ckpt = sys.argv[1]
p = pathlib.Path("deployment/slab.json")
cfg = json.loads(p.read_text())
cfg["policy"] = ckpt
cfg.setdefault("skills", {})["align_front"] = ckpt
cfg["skills"]["pull_back"] = ckpt
p.write_text(json.dumps(cfg, indent=2) + "\n")
print("rolled back ->", ckpt)
' "$CKPT"
```

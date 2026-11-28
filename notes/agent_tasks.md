# Agent task board — Saturday 28 Nov evening → Sunday 12:00

Integration branch is Derck's (`derck/generate-mesh`, with `derck/eval-benchmark` for the S01–S21
curriculum and `deployment/DEMO_RUNBOOK.md`). Gemini's stop rule (|along| ≤ 1.0 cm) and the 20 N
wrist-underside press are already applied there (5534724). Pull before starting; push often; post
results on PR #2.

Confidential, never sent to an outside service or committed: `robots.md`, `description.md`,
`Wall Mock-up Box.pdf`, the human recordings in `~/gm461_recordings`.

## Where we stand

- Turned and too-close starts: essentially solved end to end in sim (Gemini: 12/12 seated with the tight stop rule).
- **Along errors are the gap** (0/6 for every policy). A slab 2–4 cm off along drops its middle in, the
  other end reaches the end wall, the shifted end bends up onto the end rail. Drags along can't move it
  (`runs/tests/grip_along.py`); only pressing the raised end works, which is at ±60 cm while the arms
  reach ±32 cm from the front stance. People in the recordings press the end and the wool gives 1–3 cm
  lengthwise; our slab model has no lengthwise give.
- **Scenario 2 is out of reach**: from the front stance the arms end about 4 cm short of the cavity's
  centre line, so a slab on the second tray can't be touched (`runs/tests/grip_fit.py --seam`).
- Grip is not the limit in sim: hand friction 0.6–6 changes nothing in reachable drags.

## Claude A (this board's author: slab_model.py, slab_mjlab.py, viz/, GPU on Snellius)

- **A1 Lengthwise give** in the mix slab: compliant ends (1–3 cm under light press, as in the recordings),
  pull and tilt tests unchanged. Then re-measure the along cliff (now 1.2–1.4 cm) with Gemini's seating map.
- **A2 GPU**: export the seated-goal runs (model_20 / model_40) for scoring; resume the jobs that end ~23:40;
  move the main run to the 4-GPU node when it starts.
- **A3** Install the v2 reach tables (deploy press settings) when built; update the artifact page.

## Claude B (slab_env.py, slab_policy.py, press.py, deployment/)

- **B1 One deployment path**: reconcile your deployment work with Derck's runbook, router, HUD and pose
  estimator (`derck/generate-mesh`, `derck/eval-benchmark`); check the stop rule and press defaults match.
- **B2 Contact detection on hardware** (Jakob's logs on `origin/press-test`): free-air force estimate reads
  −1.3 to −2.1 N with peaks of 7.8 N, while the probe stops at 6 N. Baseline subtraction plus a short
  filter; replay the logged calibrate/probe runs offline to pick the threshold.
- **B3 Stance check** before the arms move: in Jakob's calibrate the robot stood slightly turned and an
  arm caught the tray. Warn or refuse when the stance is off.
- **B4** Score A2's exports with `slab_env.py evaluate --ends "seated,off,far edge up"`, horizon 14.

## Gemini (sim/press_in.py, sim/hand_contact_eval.py; branch gemini/press-in)

- **G1 Stance study**: with the full G1, which stances reach the slab ends (±55 cm) and the second tray?
  Try sidesteps of ±20/30/40 cm along the tray at the same standoff, and a stance at the tray's end.
  For the best sidestep, run the seating map on along 2/3/4 cm starts with an end press from there
  (re-run once A1's lengthwise give lands). Output: recommended stance sequence plus counts.
- **G2** End to end with a stance switch: front stance for alignment, sidestep for the end tuck.

## Codex (new; branch codex/scoreboard)

- **C1 One scoreboard across the evaluators.** Three harnesses give different numbers: `slab_env.py evaluate`
  (block hands), Gemini's `sim/press_in.py e2e` (full G1), Derck's `sim/eval_curriculum.py` (full G1, S01–S21).
  Run the curriculum for the candidate policies, run 6 shared starts through all three, and explain each
  disagreement (friction cone, tray give, seated metric, hand face, stop rule). Output
  `runs/scoreboard.md` + json; push; summary on PR #2.

## People (suggestions)

- **Jakob**: charge; stand the robot straight; re-run calibrate (empty tray) and probe (empty, then slab).
  For G1: can the G1 sidestep 30 cm along the tray and stand again within about ±1 cm / 2°?
  Quick rig check: back of the closed hand on the slab at 15–20 N, drag 10 cm; does it follow?
- **Derck**: keep the integration branch; merge `js/merge-derck` 532ca6c (grip tests).

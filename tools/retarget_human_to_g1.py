"""Retarget extracted GM461 human demos into Unitree G1 robot-feasible reference motions.

Maps every human stroke in `assets/reference_motions/human_demos.jsonl` into the G1's exact
kinematic & workspace envelope (`slab_policy.sweep_limit` via `slab_reach_front*.npz`,
G1-safe `<= 0.18 m` sweep cap, and physically executable G1 primitive parameters), writing:
  - `assets/reference_motions/g1_retargeted_demos.jsonl` (robot-variant reference motions)

Optionally plays back a retargeted kneeling human demo on the full PD-controlled Unitree G1
in MuJoCo (`--replay-demo`) and records a Rerun `.rrd` file.

Usage:
    .venv/bin/python tools/retarget_human_to_g1.py \
        --in assets/reference_motions/human_demos.jsonl \
        --out assets/reference_motions/g1_retargeted_demos.jsonl \
        --replay-demo booth_24 --rrd runs/rerun/g1-retargeted-human-demo.rrd
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import slab_policy as sp  # noqa: E402

RETARGETED_SOURCE = "g1_retargeted_gm461_v1"
G1_SAFE_MAX_LENGTH = 0.18


def _retarget_step_to_g1(step: dict) -> dict:
    """Map one human demonstration step into its Unitree G1 robot-feasible variant.

    Clamps start position, sweep length, and bimanual symmetry to the G1's measured reach table
    (`slab_reach_front.npz` / `slab_reach_front_both.npz`) and `<= 0.18 m` wrist-safe limit,
    and attaches both:
      - `action`: 5-dim G1-feasible action (compatible with `tools/reference_motion.py`)
      - `action_8d`: 8-dim two-independent-hand action (compatible with `--hands 2`)
      - `g1_primitive`: exact robot primitive & parameters for `sim/motion_primitives.py`
    """
    offset = np.array([step["along_cm"], step["across_cm"]], dtype=float) / 100.0
    yaw = float(sp.wrap(math.radians(step["yaw_deg"])))
    raw_act = np.clip(np.asarray(step["action"], dtype=float), -1.0, 1.0)
    bimanual = bool(step.get("bimanual", len(raw_act) >= 5 and raw_act[4] > 0.0))
    prim = str(step.get("primitive", "push_align"))

    # Query G1's actual collision-free arm reach table (arm_cut=True via slab_reach_front*.npz)
    x, y, height, heading, reach_len, on_top = sp.sweep_from_action(
        raw_act[:4], offset, yaw, stance="front", arms=True, both=bimanual
    )
    g1_len = min(float(reach_len), G1_SAFE_MAX_LENGTH)

    # Re-encode the G1-reach-clamped displacement back into normalized action space [-1, 1]
    dx = g1_len * math.cos(heading)
    dy = g1_len * math.sin(heading)
    a2 = float(np.clip(dx / sp.SWEEP, -1.0, 1.0))
    a3 = float(np.clip(dy / sp.SWEEP, -1.0, 1.0))
    a0 = float(np.clip(raw_act[0], -1.0, 1.0))
    a1 = float(np.clip(raw_act[1], -1.0, 1.0))
    a4 = 1.0 if bimanual else -1.0
    action_5d = [round(a0, 4), round(a1, 4), round(a2, 4), round(a3, 4), a4]

    # Build 8-dim two-independent-hand G1 action (left 4, right 4) tailored per primitive
    if prim == "couple_turn_cw":
        # Left hand pushes +y, right hand pulls -y (counter-moving yaw couple)
        action_8d = [-0.45, 0.0, 0.0, +0.55, +0.45, 0.0, 0.0, -0.55]
        g1_prim = {"name": "couple_turn_cw", "length_m": 0.14, "x_abs_m": 0.22}
    elif prim == "couple_turn_ccw":
        action_8d = [-0.45, 0.0, 0.0, -0.55, +0.45, 0.0, 0.0, +0.55]
        g1_prim = {"name": "couple_turn_ccw", "length_m": 0.14, "x_abs_m": 0.22}
    elif prim == "square_push":
        # Both hands at x=+-0.25 push +y against the far wall to seat without wedging
        action_8d = [-0.50, -0.85, 0.0, +0.45, +0.50, -0.85, 0.0, +0.45]
        g1_prim = {"name": "square_push", "length_m": 0.10, "x_abs_m": 0.25}
    elif prim == "scoop_lift_slide":
        side = "right" if offset[0] >= 0.0 else "left"
        if side == "right":
            action_8d = [0.0, 0.0, 0.0, 0.0, +0.35, -0.60, a2, a3]
        else:
            action_8d = [-0.35, -0.60, a2, a3, 0.0, 0.0, 0.0, 0.0]
        g1_prim = {"name": "scoop_lift_slide", "side": side, "lift_m": 0.025}
    elif prim == "top_taps":
        action_8d = [-0.30, 0.0, 0.0, 0.05, +0.30, 0.0, 0.0, 0.05]
        g1_prim = {"name": "top_taps", "points_m": [0.15, -0.15], "taps": 2}
    elif prim == "flatten_press":
        action_8d = [-0.55, 0.0, 0.0, 0.05, +0.55, 0.0, 0.0, 0.05]
        g1_prim = {"name": "flatten_press", "force_n": 35.0}
    elif prim == "pull_back":
        # Both hands pull -y cleanly within G1 safe reach
        pull_a3 = float(np.clip(min(a3, -0.25), -0.72, -0.15))
        action_8d = [-0.40, 0.35, 0.0, pull_a3, +0.40, 0.35, 0.0, pull_a3]
        g1_prim = {"name": "pull_back", "length_m": round(min(g1_len, 0.16), 3)}
    else:
        if x < 0:
            action_8d = [round(a0, 4), round(a1, 4), round(a2, 4), round(a3, 4), 0.0, 0.0, 0.0, 0.0]
        else:
            action_8d = [0.0, 0.0, 0.0, 0.0, round(a0, 4), round(a1, 4), round(a2, 4), round(a3, 4)]
        g1_prim = {"name": "push_align", "length_m": round(g1_len, 3)}

    return {
        **step,
        "action": action_5d,
        "action_8d": [round(float(v), 4) for v in action_8d],
        "g1_reachable": bool(reach_len >= 0.02 or prim in ("top_taps", "flatten_press")),
        "g1_sweep": {
            "x_m": round(float(x), 4),
            "y_m": round(float(y), 4),
            "height_m": round(float(height), 4),
            "heading_deg": round(math.degrees(heading), 1),
            "length_cm": round(g1_len * 100.0, 2),
            "on_top": bool(on_top),
        },
        "g1_primitive": g1_prim,
    }


def retarget_dataset(in_path: Path, out_path: Path) -> list[dict]:
    raw_eps = [json.loads(line) for line in in_path.read_text().splitlines() if line.strip()]
    retargeted = []
    prim_counts: Counter[str] = Counter()
    reach_ok = total_steps = 0

    for ep in raw_eps:
        g1_steps = [_retarget_step_to_g1(s) for s in ep["steps"]]
        for s in g1_steps:
            total_steps += 1
            if s["g1_reachable"]:
                reach_ok += 1
            prim_counts[s["g1_primitive"]["name"]] += 1
        retargeted.append({
            **ep,
            "source": RETARGETED_SOURCE,
            "robot": "unitree_g1_inspire_17dof",
            "retarget_weight": 2.0 if ep.get("posture") == "kneeling_g1_height" else 1.0,
            "steps": g1_steps,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in retargeted) + "\n")
    print(f"Retargeted {len(retargeted)} episodes ({total_steps} steps, G1-reachable: {reach_ok}/{total_steps} = {100*reach_ok/max(1,total_steps):.1f}%) -> {out_path}")
    print(f"G1 primitive distribution: {dict(prim_counts.most_common())}")
    return retargeted


SHOWCASE_TAKES = (
    ("booth_22", "Take 1: booth_22 (kneeling, away/pull-back)"),
    ("booth_24", "Take 2: booth_24 (kneeling, diagonal/couple-turn)"),
    ("booth_27", "Take 3: booth_27 (kneeling, toward/square-push)"),
)


def _run_single_replay(ep: dict, cfg, directory, wrist, hand, checker, layout) -> None:
    """Execute one retargeted human demo's G1 primitive sequence on full-G1 physics."""
    import mujoco
    import g1_arms as g
    from sim.level_b_eval import add_level_b_scene
    from sim.motion_primitives import execute_primitive, flatten_press
    from sim.panel_scene import ASSETS

    print(f"\n=== Replaying G1-retargeted human demo: {ep['episode_id']} ({ep['posture']}) ===", flush=True)
    print(f"  Human primitive sequence: {ep['primitive_sequence']}", flush=True)

    robot = g.SimRobot(directory, add_level_b_scene(cfg), viewer=False, fingers=cfg.sim_fingers, face=cfg.face)
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    tray1_center = np.array([cfg.standoff + dims["outer_width"] / 2, cfg.shift])
    slab_id = robot.model.body("slab").id
    slab_q = robot.model.joint("slab_free").qposadr[0]

    # Place batt at the human demo's actual initial pose (clamped to realistic G1 standoff)
    init = ep["initial_pose"]
    along0 = float(np.clip(init["along_cm"], -12.0, 12.0)) / 100.0
    across0 = float(np.clip(init["across_cm"], -10.0, 6.0)) / 100.0
    yaw0 = math.radians(float(np.clip(init["yaw_deg"], -16.0, 16.0)))
    yaw_world = math.pi / 2 + yaw0
    slab_xy = tray1_center + np.array([across0, -along0])
    robot.data.qpos[slab_q:slab_q + 7] = (*slab_xy, cfg.rim_height + dims["cavity_depth"] / 2 + 0.01,
                                          math.cos(yaw_world / 2), 0, 0, math.sin(yaw_world / 2))
    mujoco.mj_forward(robot.model, robot.data)
    for _ in range(250):
        mujoco.mj_step(robot.model, robot.data)

    def read_pose():
        pos = robot.data.xpos[slab_id][:2] - tray1_center
        rot = robot.data.xmat[slab_id].reshape(3, 3)
        wy = float(np.arctan2(rot[1, 0], rot[0, 0]))
        return float(-pos[1]), float(pos[0]), float(sp.wrap(wy - math.pi / 2))

    player = g.Player(robot, wrist, speed=cfg.speed)
    rng = np.random.default_rng(0)
    player.engage()
    player.move(layout["transit"], label="transit")

    # Execute the deduplicated human primitive sequence as G1 robot variants
    seen_prims = []
    for step in ep["steps"]:
        pname = step["g1_primitive"]["name"]
        if pname in ("couple_turn_cw", "couple_turn_ccw", "scoop_lift_slide", "square_push", "top_taps", "flatten_press"):
            if not seen_prims or seen_prims[-1] != pname:
                seen_prims.append(pname)
    if "flatten_press" not in seen_prims:
        seen_prims.append("flatten_press")

    for idx, pname in enumerate(seen_prims, start=1):
        pose = read_pose()
        print(f"  step {idx}/{len(seen_prims)}: G1 executing [{pname}] from pose=({pose[0]*100:+.1f},{pose[1]*100:+.1f})cm yaw={math.degrees(pose[2]):+.1f}deg", flush=True)
        try:
            if pname == "flatten_press":
                flatten_press(player, wrist, cfg, layout, force=35.0)
            else:
                execute_primitive(pname, player, hand, checker, cfg, layout, pose, rng=rng)
            after = read_pose()
            print(f"    -> pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm yaw={math.degrees(after[2]):+.1f}deg", flush=True)
        except g.Abort as exc:
            print(f"    -> G1 guard/abort: {exc} (recovering to hover)", flush=True)
            player.target = player.robot.state()[0].copy()
            player.move([layout["transit"][-1]], label="recover")

    player.release()


def _init_g1_planner(model_dir: str):
    import g1_arms as g
    import press

    cfg = press.parse(["sweep", "--face", "palm", "--sim-fingers", "0.35", "--model-dir", model_dir, "--overpress", "0.02", "--inward", "0.06"])
    directory = g.model_directory(cfg.model_dir)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
    checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(wrist, checker, cfg)
    if layout is None:
        raise RuntimeError("no clear transit layout")
    return cfg, directory, wrist, hand, checker, layout


def replay_retargeted_demo(episodes: list[dict], episode_id: str, rrd_out: Path, model_dir: str) -> None:
    """Execute one retargeted human demo's G1 primitive sequence on full-G1 physics and record Rerun."""
    from viz import mjrr

    ep = next((e for e in episodes if e["episode_id"] == episode_id), episodes[0])
    cfg, directory, wrist, hand, checker, layout = _init_g1_planner(model_dir)

    rrd_out.parent.mkdir(parents=True, exist_ok=True)
    mjrr.start(application="singelarity_g1_retargeted_human", out=rrd_out, spawn=False)
    recorder = mjrr.Recorder(fps=30).install()
    try:
        _run_single_replay(ep, cfg, directory, wrist, hand, checker, layout)
    finally:
        recorder.finish()
    print(f"Recorded G1-retargeted human demo -> {rrd_out}", flush=True)


def replay_showcase(episodes: list[dict], rrd_out: Path, model_dir: str) -> None:
    """Replay 3 diverse kneeling human demos sequentially on full-G1 physics into one Rerun file."""
    import rerun as rr
    from viz import mjrr

    ep_by_id = {e["episode_id"]: e for e in episodes}
    cfg, directory, wrist, hand, checker, layout = _init_g1_planner(model_dir)

    rrd_out.parent.mkdir(parents=True, exist_ok=True)
    mjrr.start(application="singelarity_g1_retargeted_showcase", out=rrd_out, spawn=False)
    recorder = mjrr.Recorder(fps=30).install()
    try:
        for idx, (ep_id, label) in enumerate(SHOWCASE_TAKES):
            if ep_id not in ep_by_id:
                raise KeyError(f"Showcase episode {ep_id!r} not found in retargeted dataset")
            rr.log(
                f"labels/{ep_id}",
                rr.Points3D([[0.0, 2.0 * idx, 1.75]], labels=[label], radii=[0.015]),
                static=True,
            )
            _run_single_replay(ep_by_id[ep_id], cfg, directory, wrist, hand, checker, layout)
    finally:
        recorder.finish()
    print(f"Recorded 3-take G1-retargeted human showcase -> {rrd_out}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in", dest="in_path", type=Path, default=REPO / "assets/reference_motions/human_demos.jsonl")
    parser.add_argument("--out", type=Path, default=REPO / "assets/reference_motions/g1_retargeted_demos.jsonl")
    parser.add_argument("--replay-demo", type=str, default=None, help="Optional episode_id to replay on full G1 (e.g. booth_24)")
    parser.add_argument("--replay-showcase", action="store_true", help="Replay 3 diverse kneeling human demos (booth_22, booth_24, booth_27) sequentially into one Rerun file")
    parser.add_argument("--rrd", type=Path, default=None, help="Output Rerun .rrd path")
    parser.add_argument("--model-dir", default=".build/palm-upload/inspire-hand-dfq")
    args = parser.parse_args()

    eps = retarget_dataset(args.in_path, args.out)
    if args.replay_showcase:
        rrd_out = args.rrd or (REPO / "runs/rerun/g1-retargeted-human-showcase.rrd")
        replay_showcase(eps, rrd_out, args.model_dir)
    elif args.replay_demo:
        rrd_out = args.rrd or (REPO / "runs/rerun/g1-retargeted-human-demo.rrd")
        replay_retargeted_demo(eps, args.replay_demo, rrd_out, args.model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

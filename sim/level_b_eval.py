"""Level B evaluator & Rerun visualizer: full Unitree G1 physically pushing the biaxial-firm slab.

Combines press.py's PD-controlled G1 + Inspire hands with sim/flexible_slab.py's calibrated
biaxial-firm deformable batt (mu = 1.38 on timber) in ONE MuJoCo scene — no hand block proxy.

    .venv/bin/python -m sim.level_b_eval --policy runs/5090_live/s1_iter50.npz --out runs/rerun/level-b-g1.rrd
    .venv/bin/rerun runs/rerun/level-b-g1.rrd
"""

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from sim.flexible_slab import add_flexible_slab
from sim.panel_scene import ASSETS, vec
from slab_model import add_mixed_slab

DEFAULT_FRICTION = 1.3


def add_level_b_scene(cfg, slab_model="mix", friction=DEFAULT_FRICTION):
    """Add both measured trays + the deformable batt to the G1 scene."""
    dims = json.loads((ASSETS / "dimensions.json").read_text())

    def scene(root):
        option = root.find("option")
        if option is None:
            option = ET.SubElement(root, "option")
        option.set("cone", "elliptic")
        option.set("impratio", "10")

        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        if asset.find("material[@name='insulation']") is None:
            ET.SubElement(asset, "texture", name="insulation", type="2d", file=str(ASSETS / "insulation.png"))
            ET.SubElement(asset, "material", name="insulation", texture="insulation", texuniform="false", specular=".08")

        world = root.find("worldbody")
        yaw = np.radians(cfg.yaw_deg)
        frame = ET.SubElement(world, "body", name="trays", pos=f"{cfg.standoff} {cfg.shift} 0",
                              quat=f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}")
        width, length, rim = dims["outer_width"], dims["outer_length"], dims["rim_width"]
        depth, back = dims["cavity_depth"], dims["backing_thickness"]

        def box(name, centre, size, rgba):
            ET.SubElement(frame, "geom", name=name, type="box", pos=" ".join(f"{v:.4f}" for v in centre),
                          size=" ".join(f"{v / 2:.4f}" for v in size), rgba=rgba,
                          contype="1", conaffinity="3", priority="1",
                          friction=f"{friction} .01 .001", solref="0.012 1.0", solimp="0.7 0.98 0.008 0.5 2")

        for index, offset in enumerate((0.0, width + cfg.tray_gap), start=1):
            timber, osb, rail_z = "0.86 0.74 0.52 1", "0.80 0.70 0.45 1", cfg.rim_height - depth / 2
            box(f"tray{index}_backing", (offset + width / 2, 0, cfg.rim_height - depth - back / 2), (width, length, back), osb)
            box(f"tray{index}_near_rail", (offset + rim / 2, 0, rail_z), (rim, length, depth), timber)
            box(f"tray{index}_far_rail", (offset + width - rim / 2, 0, rail_z), (rim, length, depth), timber)
            for sign, end in ((-1, "right"), (1, "left")):
                box(f"tray{index}_end_rail_{end}", (offset + width / 2, sign * (length - rim) / 2, rail_z),
                    (dims["inner_width"], rim, depth), timber)

        # Deformable batt: local +X is its 121 cm length, rotated +90 deg around Z
        # to align with the tray's Y axis in press.py's G1 world frame.
        slab_z = cfg.rim_height + depth / 2 + 0.015
        slab = ET.SubElement(world, "body", name="slab", pos=vec((cfg.standoff + width / 2, cfg.shift, slab_z)),
                             quat=vec((np.sqrt(0.5), 0, 0, np.sqrt(0.5))))
        ET.SubElement(slab, "freejoint", name="slab_free")
        deformable = root.find("deformable") or ET.SubElement(root, "deformable")
        tendons = root.find("tendon") or ET.SubElement(root, "tendon")
        if slab_model == "mix":
            add_mixed_slab(slab, dims, deformable, tendons=tendons)
        else:
            add_flexible_slab(slab, dims, deformable, tendons=tendons, slab_model=slab_model)
        # Allow G1 hand/arm geoms (contype=1) to collide cleanly with slab geoms (contype=2, conaffinity=1).
        for geom in slab.findall(".//geom[@type='box']"):
            geom.set("rgba", "0.62 0.50 0.36 1")
            geom.set("group", "0")

    return scene


def run_episode(policy, cfg, directory, wrist, hand, plan_checker, layout,
                along_cm, across_cm, yaw_deg, sweeps, finish_press=True,
                press_passes=2, press_force=20.0, friction=DEFAULT_FRICTION,
                slab_model="mix", record_out=None, spawn=False, router=None,
                skills=None, max_length=None):
    import g1_arms as g
    import press
    import slab_policy

    recorder = None
    if record_out is not None or spawn:
        from viz import mjrr
        if record_out is not None:
            record_out.parent.mkdir(parents=True, exist_ok=True)
        mjrr.start(application="singelarity_level_b", out=None if spawn else record_out, spawn=spawn)
        recorder = mjrr.Recorder(fps=30).install()

    robot = g.SimRobot(directory, add_level_b_scene(cfg, slab_model=slab_model, friction=friction),
                       viewer=False, fingers=cfg.sim_fingers, face=cfg.face)
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    tray1_center = np.array([cfg.standoff + dims["outer_width"] / 2, cfg.shift])
    slab_id = robot.model.body("slab").id
    slab_q = robot.model.joint("slab_free").qposadr[0]
    base_geoms = [
        gid for gid in range(robot.model.ngeom)
        if (mujoco.mj_id2name(robot.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("base_")
    ]

    yaw_world = np.pi / 2 + np.radians(yaw_deg)
    slab_xy = tray1_center + np.array([across_cm / 100.0, -along_cm / 100.0])
    robot.data.qpos[slab_q:slab_q + 7] = (*slab_xy, cfg.rim_height + dims["cavity_depth"] / 2 + 0.01,
                                          np.cos(yaw_world / 2), 0, 0, np.sin(yaw_world / 2))
    mujoco.mj_forward(robot.model, robot.data)
    for _ in range(250):
        mujoco.mj_step(robot.model, robot.data)

    def read_pose():
        pos = robot.data.xpos[slab_id][:2] - tray1_center
        rot = robot.data.xmat[slab_id].reshape(3, 3)
        world_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        return float(-pos[1]), float(pos[0]), float(slab_policy.wrap(world_yaw - np.pi / 2))

    def seated_height_cm():
        return (float(robot.data.xpos[slab_id][2]) - (cfg.rim_height - dims["cavity_depth"] / 2)) * 100.0

    def max_edge_cm():
        floor_z = cfg.rim_height - dims["cavity_depth"]
        highest = -np.inf
        for gid in base_geoms:
            half = robot.model.geom_size[gid]
            corners = np.array([[sx * half[0], sy * half[1], -half[2]] for sx in (-1, 1) for sy in (-1, 1)])
            world_z = robot.data.geom_xpos[gid][2] + corners @ robot.data.geom_xmat[gid].reshape(3, 3)[2]
            highest = max(highest, float(world_z.max()))
        return (highest - floor_z) * 100.0 if base_geoms else seated_height_cm()

    player = g.Player(robot, wrist, speed=cfg.speed)
    rng = np.random.default_rng(0)
    aborts = 0
    sweeps_done = 0

    start_pose = read_pose()
    print(f"Start Level B pose: along={start_pose[0]*100:+.1f}cm across={start_pose[1]*100:+.1f}cm yaw={np.degrees(start_pose[2]):+.1f}deg", flush=True)
    player.engage()
    try:
        player.move(layout["transit"], label="transit")
    except g.Abort as exc:
        aborts += 1
        print(f"  transit abort: {exc}", flush=True)
        player.release()
        if recorder is not None:
            recorder.finish()
        return {"aligned": False, "aborts": aborts, "sweeps": 0,
                "height_cm": seated_height_cm(), "max_edge_cm": max_edge_cm(), "pose": read_pose()}

    prev_pose, last_act = None, np.zeros(4, dtype=np.float32)
    aligned = False
    consecutive_aborts = 0
    recent_sweeps = []
    for k in range(1, sweeps + 1):
        pose = read_pose()
        is_ready = slab_policy.ready_to_press(pose[:2], pose[2])
        active_pol = policy
        use_sample = False
        skill_label = ""
        if router is not None and skills:
            state = {
                "along_cm": pose[0] * 100.0,
                "across_cm": pose[1] * 100.0,
                "yaw_deg": float(np.degrees(pose[2])),
                "ready_to_press": is_ready,
                "sweeps_used": k - 1,
                "max_sweeps": sweeps,
                "consecutive_aborts": consecutive_aborts,
                "adjacent_tray_filled": False,
                "recent_sweeps": recent_sweeps[-3:],
            }
            dec = router.route(state)
            print(f"  [router:{dec.source}] skill={dec.skill} conf={dec.confidence:.2f} qual={dec.alignment_quality} sample={dec.use_stochastic_sample}", flush=True)
            if dec.skill == "finish_press" and is_ready:
                print(f"sweep {k}: router -> finish_press!", flush=True)
                aligned = True
                break
            if dec.skill == "abort":
                print(f"sweep {k}: router -> abort ({dec.reason})", flush=True)
                break
            if dec.skill == "recover_hover":
                player.target = player.robot.state()[0].copy()
                player.move([layout["transit"][-1]], label="recover")
                continue
            if str(REPO / "deployment") not in sys.path:
                sys.path.insert(0, str(REPO / "deployment"))
            from policies.router import PRIMITIVE_SKILLS
            if dec.skill in PRIMITIVE_SKILLS:
                from sim.motion_primitives import execute_primitive
                print(f"sweep {k}: [primitive:{dec.skill}] executing physical G1 primitive...", flush=True)
                sweeps_done += 1
                try:
                    pres = execute_primitive(dec.skill, player, hand, plan_checker, cfg, layout, pose, rng=rng)
                    after = read_pose()
                    consecutive_aborts = 0
                    recent_sweeps.append({
                        "skill": dec.skill,
                        "delta_along_cm": round((after[0] - pose[0]) * 100.0, 2),
                        "delta_across_cm": round((after[1] - pose[1]) * 100.0, 2),
                        "delta_yaw_deg": round(float(np.degrees(after[2] - pose[2])), 2),
                        "covered_cm": float(pres.get("covered_cm", 0.0)),
                        "stopped": pres.get("stopped"),
                    })
                    print(f"  primitive {dec.skill} done -> pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm yaw={np.degrees(after[2]):+.1f}deg", flush=True)
                except g.Abort as exc:
                    aborts += 1
                    consecutive_aborts += 1
                    recent_sweeps.append({"skill": dec.skill, "delta_along_cm": 0.0, "delta_across_cm": 0.0, "stopped": str(exc)})
                    print(f"  primitive abort: {exc}", flush=True)
                    try:
                        player.target = player.robot.state()[0].copy()
                        player.move([layout["transit"][-1]], label="recover")
                    except g.Abort:
                        pass
                prev_pose, last_act = pose, np.zeros(4, dtype=np.float32)
                continue
            active_pol = skills.get(dec.skill, policy)
            use_sample = dec.use_stochastic_sample
            skill_label = f"[{dec.skill}] "
        elif is_ready:
            print(f"sweep {k}: slab aligned -> ready_to_press!", flush=True)
            aligned = True
            break
        hist = (np.zeros(4), np.zeros(2), 0.0) if prev_pose is None else (
            last_act, np.array(pose[:2]) - np.array(prev_pose[:2]), pose[2] - prev_pose[2])
        choice = slab_policy.decide(active_pol, *pose, sweeps_left=1 - (k - 1) / 14.0,
                                    sample=use_sample, history=hist, max_length=max_length)
        sweep = (choice["x"], choice["y"], choice["height_above_rim"], choice["heading"], choice["length"])
        kind = ("two-hand " if choice["bimanual"] else "") + ("drag" if choice["on_top"] else "push")
        print(f"sweep {k}: {skill_label}{kind} start=({sweep[0]:+.2f},{sweep[1]:+.2f}) len={sweep[4]*100:.1f}cm", flush=True)
        sweeps_done += 1
        try:
            planner = press.plan_bimanual_sweep if choice["bimanual"] else press.plan_sweep
            planned = planner(hand, plan_checker, cfg, layout, sweep, rng)
            res = press.run_sweep(player, hand, cfg, planned)
            after = read_pose()
            consecutive_aborts = 0
            recent_sweeps.append({
                "skill": skill_label.strip("[] ") or "default",
                "delta_along_cm": round((after[0] - pose[0]) * 100.0, 2),
                "delta_across_cm": round((after[1] - pose[1]) * 100.0, 2),
                "delta_yaw_deg": round(float(np.degrees(after[2] - pose[2])), 2),
                "covered_cm": res["covered_cm"],
                "stopped": res["stopped"],
            })
            print(f"  G1 {res['side']} covered={res['covered_cm']}cm stopped={res['stopped']} -> "
                  f"pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm yaw={np.degrees(after[2]):+.1f}deg", flush=True)
        except g.Abort as exc:
            aborts += 1
            consecutive_aborts += 1
            recent_sweeps.append({"skill": skill_label.strip("[] ") or "default", "delta_along_cm": 0.0, "delta_across_cm": 0.0, "stopped": str(exc)})
            print(f"  planner abort: {exc}", flush=True)
            try:
                player.target = player.robot.state()[0].copy()
                player.move([layout["transit"][-1]], label="recover")
            except g.Abort:
                pass
        prev_pose, last_act = pose, np.asarray(choice["action"][:4], dtype=np.float32)

    if not aligned:
        pose = read_pose()
        aligned = slab_policy.ready_to_press(pose[:2], pose[2])
    if aligned and finish_press:
        print(f"Running {press_passes}x G1 finishing press pass (force={press_force:.0f}N)...", flush=True)
        press_layout = {**layout, "transit": [layout["transit"][-1]]}
        for p_idx in range(press_passes):
            try:
                press_results = press.run_pass(player, wrist, cfg, press_layout, pause=lambda _: None,
                                               limit=press_force, hold=cfg.hold)
                after = read_pose()
                print(f"  pass {p_idx + 1} done ({len(press_results)} pts) -> "
                      f"pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm yaw={np.degrees(after[2]):+.1f}deg "
                      f"height_above_seated={seated_height_cm():+.1f}cm max_edge={max_edge_cm():+.1f}cm", flush=True)
            except g.Abort as exc:
                aborts += 1
                print(f"  finishing press abort: {exc}", flush=True)
                break

    player.release()
    if recorder is not None:
        recorder.finish()
        print(f"Recorded true single-scene Level B G1 demo -> {record_out}")
    return {"aligned": aligned, "aborts": aborts, "sweeps": sweeps_done,
            "height_cm": seated_height_cm(), "max_edge_cm": max_edge_cm(), "pose": read_pose()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", type=Path, help="Single trained .npz or .zip policy")
    parser.add_argument("--policies", type=Path, nargs="+", help="Multiple policies to race side-by-side on full G1s in one Rerun scene")
    parser.add_argument("--model-dir", default=".build/palm-upload/inspire-hand-dfq")
    parser.add_argument("--along-cm", type=float, default=8.0, help="Initial slab along offset (cm)")
    parser.add_argument("--across-cm", type=float, default=-9.0, help="Initial slab across offset (cm)")
    parser.add_argument("--yaw-deg", type=float, default=5.0, help="Initial slab yaw (deg)")
    parser.add_argument("--sweeps", type=int, default=10, help="Max sweeps to execute")
    parser.add_argument("--no-finish-press", action="store_true", help="Skip the finishing press pass when aligned")
    parser.add_argument("--press-passes", type=int, default=1, help="Number of G1 finishing press passes when aligned")
    parser.add_argument("--press-force", type=float, default=20.0, help="Finishing press force limit (N)")
    parser.add_argument("--overpress", type=float, default=0.02, help="Finishing press depth below rim (m)")
    parser.add_argument("--inward", type=float, default=0.06, help="Finishing press inward distance from near inner face (m)")
    parser.add_argument("--friction", type=float, default=DEFAULT_FRICTION, help="Timber tray friction mu")
    parser.add_argument("--slab-model", default="mix", help="Slab physics model ('mix' default with firm 8mm tray give, or 'biaxial-firm')")
    parser.add_argument("--sweep-contact", type=float, default=-0.02, help="Contact point along hand for sweeps (m from hand base)")
    parser.add_argument("--max-length", type=float, default=None, help="Optional sweep length cap (m), e.g. 0.18 for --g1-safe policies")
    parser.add_argument("--router", choices=("none", "heuristic", "decisions"), default="none",
                        help="Optional multi-skill router (uses deployment/slab.json skills)")
    parser.add_argument("--with-primitives", action="store_true",
                        help="Expose G1 motion primitives (couple_turn, square_push, scoop_lift_slide, top_taps) to the router")
    parser.add_argument("--face", choices=("palm", "back"), default="back", help="Which side of the hand contacts the slab (default: back)")
    parser.add_argument("--sim-fingers", type=float, default=0.35, help="Simulated Inspire finger curl (0=open palm, 1.7=closed fist)")
    parser.add_argument("--suite", action="store_true", help="Run a 6-start Level B benchmark (toward, diagonal, along)")
    parser.add_argument("--out", type=Path, default=REPO / "runs/rerun/level-b-g1.rrd")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()
    if not args.policy and not args.policies:
        parser.error("pass either --policy or --policies")

    import g1_arms as g
    import press
    import slab_policy

    cfg = press.parse(["sweep", "--face", args.face, "--sweep-contact", str(args.sweep_contact),
                       "--fingers-up-deg", "-15", "5", "--sim-fingers", str(args.sim_fingers),
                       "--model-dir", args.model_dir, "--overpress", str(args.overpress),
                       "--inward", str(args.inward)])
    directory = g.model_directory(cfg.model_dir)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)

    plan_checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(wrist, plan_checker, cfg)
    if layout is None:
        raise SystemExit("no clear transit layout")

    if args.policies:
        from viz import mjrr
        import rerun as rr
        args.out.parent.mkdir(parents=True, exist_ok=True)
        mjrr.start(application="singelarity_g1_race", out=None if args.spawn else args.out, spawn=args.spawn)
        recorder = mjrr.Recorder(fps=20).install()
        for idx, ppath in enumerate(args.policies):
            print(f"\n=== G1 #{idx + 1}: {ppath.stem} ===", flush=True)
            rr.log(f"labels/{ppath.stem}",
                   rr.Points3D([[0.0, 2.0 * idx, 1.75]], labels=[f"G1 #{idx + 1}: {ppath.stem}"], radii=[0.015]),
                   static=True)
            pol = slab_policy.load_policy(str(ppath))
            run_episode(pol, cfg, directory, wrist, hand, plan_checker, layout,
                        args.along_cm, args.across_cm, args.yaw_deg, args.sweeps,
                        finish_press=not args.no_finish_press,
                        press_passes=args.press_passes, press_force=args.press_force,
                        friction=args.friction, slab_model=args.slab_model,
                        record_out=None, spawn=False)
        recorder.finish()
        print(f"Recorded {len(args.policies)}-G1 side-by-side race -> {args.out}")
        return 0

    policy = slab_policy.load_policy(str(args.policy))
    router = None
    skills = None
    if args.router != "none":
        sys.path.insert(0, str(REPO / "deployment"))
        from policies.router import PRIMITIVE_SKILLS, build_router
        slab_cfg = json.loads((REPO / "deployment/slab.json").read_text())
        skills = {name: slab_policy.load_policy(str(REPO / path))
                  for name, path in slab_cfg.get("skills", {}).items() if (REPO / path).is_file()}
        avail = list(skills.keys()) + (list(PRIMITIVE_SKILLS) if args.with_primitives else [])
        router = build_router({"router": {"mode": args.router, "timeout_s": 3.0}}, avail)

    if args.suite:
        cases = [
            ("toward_1", 8.0, -9.0, 5.0),
            ("toward_2", -6.0, -10.0, -4.0),
            ("diagonal_1", 4.0, -5.0, 14.0),
            ("diagonal_2", -4.0, -4.0, -14.0),
            ("along_1", 12.0, -3.0, 3.0),
            ("along_2", -12.0, -3.0, -3.0),
        ]
        results = []
        for name, along_cm, across_cm, yaw_deg in cases:
            print(f"\n=== Level B Suite: {name} ===", flush=True)
            res = run_episode(policy, cfg, directory, wrist, hand, plan_checker, layout,
                              along_cm, across_cm, yaw_deg, args.sweeps,
                              finish_press=not args.no_finish_press,
                              press_passes=args.press_passes, press_force=args.press_force,
                              friction=args.friction, slab_model=args.slab_model,
                              router=router, skills=skills, max_length=args.max_length)
            results.append((name, res))
        ok = sum(1 for _, r in results if r["aligned"])
        zero_abort = sum(1 for _, r in results if r["aborts"] == 0)
        print(f"\n=== LEVEL B SUITE SUMMARY ({args.policy.name}) ===")
        for name, r in results:
            p = r["pose"]
            print(f"  {name:11s}: aligned={str(r['aligned']):5s} aborts={r['aborts']} sweeps={r['sweeps']:2d} "
                  f"z={r['height_cm']:+5.1f}cm max_edge={r['max_edge_cm']:+5.1f}cm "
                  f"pose=({p[0]*100:+5.1f},{p[1]*100:+5.1f})cm yaw={np.degrees(p[2]):+5.1f}deg")
        print(f"TOTAL aligned: {ok}/{len(results)} ({100*ok/len(results):.0f}%), zero-abort: {zero_abort}/{len(results)}")
        return 0

    res = run_episode(policy, cfg, directory, wrist, hand, plan_checker, layout,
                      args.along_cm, args.across_cm, args.yaw_deg, args.sweeps,
                      finish_press=not args.no_finish_press,
                      press_passes=args.press_passes, press_force=args.press_force,
                      friction=args.friction, slab_model=args.slab_model,
                      record_out=args.out, spawn=args.spawn,
                      router=router, skills=skills, max_length=args.max_length)
    p = res["pose"]
    print(f"Result: aligned={res['aligned']} aborts={res['aborts']} sweeps={res['sweeps']} "
          f"height_above_seated={res['height_cm']:+.1f}cm max_edge={res['max_edge_cm']:+.1f}cm "
          f"pose=({p[0]*100:+.1f},{p[1]*100:+.1f})cm yaw={np.degrees(p[2]):+.1f}deg", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

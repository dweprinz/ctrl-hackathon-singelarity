"""Full-G1 Evaluation Benchmark Runner (Single-Policy & Head-to-Head Multi-Policy Matrix).

Supports both:
1. 5-Primitive Statistical Benchmark Suite (`--primitive-suite`, `--primitives P1,P2`, `--per-category 15`)
2. 21-Setting Physical Rig-Card Curriculum (`--settings S01-S21`, `--tiers A,B,C`, `--rig-card`)

Examples:
    .venv/bin/python -m benchmarks.runner --list-primitives
    .venv/bin/python -m benchmarks.runner --rig-card
    .venv/bin/python -m benchmarks.runner \\
        --policy runs/5090_live/v3_single_tight_pull_iter125.npz \\
        --primitive-suite --per-category 15 --router heuristic --with-primitives
    .venv/bin/python -m benchmarks.runner \\
        --policies runs/5090_live/v3_single_tight_pull_iter125.npz runs/5090_live/v4_g1_safe_tight_iter125.npz \\
        --primitive-suite --per-category 15 --router heuristic --with-primitives
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.suite import (
    DEFAULT_PER_CATEGORY,
    DEFAULT_PRIMITIVE_SEED,
    SEATED_MAX_EDGE_CM,
    CurriculumGroup,
    CurriculumSetting,
    corner_overhang_cm,
    format_primitives_markdown,
    format_rig_card_markdown,
    select_cases,
    select_primitive_cases,
)
from sim.flexible_slab import SEGMENTS, add_flexible_slab
from sim.panel_scene import ASSETS, SLAB_TRAY_FRICTION, vec
import slab_policy

# Calibrated for Juell's js/slab-calib 10 mm oversize mix slab (matches slab_env.py tray give).
SOFT_TRAY_SOLREF = "0.02 1.0"
SOFT_TRAY_SOLIMP = "0.3 0.95 0.02 0.5 2"


def _add_slab(body, dims, deformable, tendons, slab_model: str) -> str:
    """Attach the requested deformable slab model, preferring slab_model.add_mixed_slab for 'mix'."""
    if slab_model == "mix":
        try:
            import slab_model as sm

            if hasattr(sm, "add_mixed_slab"):
                sm.add_mixed_slab(body, dims, deformable, tendons=tendons)
                return "mix"
        except Exception as exc:
            print(
                f"[benchmarks] slab_model.add_mixed_slab unavailable ({exc}); falling back to biaxial-firm",
                flush=True,
            )
        add_flexible_slab(body, dims, deformable, tendons=tendons, slab_model="biaxial-firm")
        return "biaxial-firm"
    add_flexible_slab(body, dims, deformable, tendons=tendons, slab_model=slab_model)
    return slab_model


def add_curriculum_scene(
    cfg,
    slab_model: str = "mix",
    friction: float = SLAB_TRAY_FRICTION,
    filled_tray: bool = False,
):
    """Build the full-G1 curriculum scene with elliptic cone, firm 8 mm edge-give tray contacts, and deformable batt."""
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    resolved = {"slab_model": slab_model}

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
            ET.SubElement(
                asset, "material", name="insulation", texture="insulation", texuniform="false", specular=".08"
            )

        world = root.find("worldbody")
        yaw = np.radians(cfg.yaw_deg)
        frame = ET.SubElement(
            world,
            "body",
            name="trays",
            pos=f"{cfg.standoff} {cfg.shift} 0",
            quat=f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}",
        )
        width, length, rim = dims["outer_width"], dims["outer_length"], dims["rim_width"]
        depth, back = dims["cavity_depth"], dims["backing_thickness"]

        def box(name, centre, size, rgba, geom_friction=friction):
            ET.SubElement(
                frame,
                "geom",
                name=name,
                type="box",
                pos=" ".join(f"{v:.4f}" for v in centre),
                size=" ".join(f"{v / 2:.4f}" for v in size),
                rgba=rgba,
                contype="1",
                conaffinity="3",
                priority="1",
                friction=f"{geom_friction} .01 .001",
                solref=SOFT_TRAY_SOLREF,
                solimp=SOFT_TRAY_SOLIMP,
            )

        for index, offset in enumerate((0.0, width + cfg.tray_gap), start=1):
            timber, osb, rail_z = "0.86 0.74 0.52 1", "0.80 0.70 0.45 1", cfg.rim_height - depth / 2
            box(
                f"tray{index}_backing",
                (offset + width / 2, 0, cfg.rim_height - depth - back / 2),
                (width, length, back),
                osb,
            )
            box(f"tray{index}_near_rail", (offset + rim / 2, 0, rail_z), (rim, length, depth), timber)
            box(f"tray{index}_far_rail", (offset + width - rim / 2, 0, rail_z), (rim, length, depth), timber)
            for sign, end in ((-1, "right"), (1, "left")):
                box(
                    f"tray{index}_end_rail_{end}",
                    (offset + width / 2, sign * (length - rim) / 2, rail_z),
                    (dims["inner_width"], rim, depth),
                    timber,
                )

        if filled_tray:
            # Scenario 2: tray 2 already holds a seated batt flush with the rim top.
            tray2_offset = width + cfg.tray_gap
            box(
                "tray2_installed_batt",
                (tray2_offset + width / 2, 0.0, cfg.rim_height - depth / 2),
                (dims["inner_width"] - 0.004, dims["inner_length"] - 0.004, depth),
                "0.58 0.47 0.34 1",
                geom_friction=0.8,
            )

        slab_z = cfg.rim_height + depth / 2 + 0.015
        slab = ET.SubElement(
            world,
            "body",
            name="slab",
            pos=vec((cfg.standoff + width / 2, cfg.shift, slab_z)),
            quat=vec((np.sqrt(0.5), 0, 0, np.sqrt(0.5))),
        )
        ET.SubElement(slab, "freejoint", name="slab_free")
        deformable = root.find("deformable")
        if deformable is None:
            deformable = ET.SubElement(root, "deformable")
        tendons = root.find("tendon")
        if tendons is None:
            tendons = ET.SubElement(root, "tendon")
        resolved["slab_model"] = _add_slab(slab, dims, deformable, tendons, slab_model)

        for geom in slab.findall(".//geom[@type='box']"):
            geom.set("rgba", "0.62 0.50 0.36 1")
            geom.set("group", "0")

    return scene, resolved


def _build_edge_readers(model, dims):
    """Build 13-section (section_0..section_12) outer long-edge body pairs for true max_edge_cm."""
    every = {model.body(b).name for b in range(model.nbody)}
    strip_half = (dims["inner_width"] - 0.004) / 6.0  # half of one outer lane (width / 3 / 2)
    full_half = (dims["inner_width"] - 0.004) / 2.0

    for pattern in ("section_{}_{}", "section_{}_side{}"):
        pairs = []
        ok = True
        for i in range(SEGMENTS):
            n0, n2 = pattern.format(i, 0), pattern.format(i, 2)
            if n0 in every and n2 in every:
                pairs.append((model.body(n0).id, model.body(n2).id))
            else:
                ok = False
                break
        if ok:
            return "split", pairs, strip_half

    center = SEGMENTS // 2
    bodies = []
    for i in range(SEGMENTS):
        name = "slab" if i == center and f"section_{i}" not in every else f"section_{i}"
        bodies.append(model.body(name).id)
    return "single", bodies, full_half


def measure_corner_heights_cm(model, data, edge_reader, seated_z: float, tray1_center: np.ndarray) -> dict:
    """Measure 4-quadrant/corner heights above seated_z (cm) + highest popped point in tray frame.

    Returns dict with keys:
      near_L, near_R, far_L, far_R (cm above seated_z),
      max_edge_cm, min_edge_cm,
      peak_along_m, peak_inward_m (clamped into G1's verified reachable press envelope).
    """
    mode, items, half_w = edge_reader
    pts = []
    if mode == "split":
        for bid0, bid2 in items:
            y0 = data.xmat[bid0].reshape(3, 3)[:, 1]
            y2 = data.xmat[bid2].reshape(3, 3)[:, 1]
            pts.append(data.xpos[bid0] - half_w * y0)
            pts.append(data.xpos[bid2] + half_w * y2)
    else:
        for bid in items:
            y_axis = data.xmat[bid].reshape(3, 3)[:, 1]
            pts.append(data.xpos[bid] - half_w * y_axis)
            pts.append(data.xpos[bid] + half_w * y_axis)

    quads = {"near_L": [], "near_R": [], "far_L": [], "far_R": []}
    peak_z = -1e9
    peak_xy = None
    zs = []
    for p in pts:
        z_cm = (float(p[2]) - seated_z) * 100.0
        zs.append(z_cm)
        rel_x = float(p[0] - tray1_center[0])   # - = near robot, + = far from robot
        rel_y = float(p[1] - tray1_center[1])   # + = robot's left, - = robot's right
        side_lr = "L" if rel_y >= 0.0 else "R"
        side_nf = "far" if rel_x >= 0.0 else "near"
        quads[f"{side_nf}_{side_lr}"].append(z_cm)
        if z_cm > peak_z:
            peak_z = z_cm
            peak_xy = (rel_x, rel_y)

    # Convert peak_xy to press.tray_point (along = +left, inward = distance from near inner face).
    # Verified G1 back-of-hand reach: inward=0.06 -> |along|<=0.36; inward=0.10 -> |along|<=0.30; inward=0.14 -> |along|<=0.20.
    raw_along = peak_xy[1] if peak_xy else 0.0
    raw_inward = (peak_xy[0] + 0.25875) if peak_xy else 0.06
    peak_inward = float(np.clip(raw_inward, 0.06, 0.14))
    max_along = 0.36 if peak_inward <= 0.08 else (0.30 if peak_inward <= 0.12 else 0.20)
    peak_along = float(np.clip(raw_along, -max_along, max_along))

    return {
        "near_L": round(max(quads["near_L"]) if quads["near_L"] else 0.0, 2),
        "near_R": round(max(quads["near_R"]) if quads["near_R"] else 0.0, 2),
        "far_L": round(max(quads["far_L"]) if quads["far_L"] else 0.0, 2),
        "far_R": round(max(quads["far_R"]) if quads["far_R"] else 0.0, 2),
        "max_edge_cm": round(max(zs), 2),
        "min_edge_cm": round(min(zs), 2),
        "peak_along_m": round(peak_along, 3),
        "peak_inward_m": round(peak_inward, 3),
    }


def measure_max_edge_cm(model, data, edge_reader, seated_z: float) -> tuple[float, float]:
    """Return (max_edge_cm, min_edge_cm) across both long edges of all 13 sections above seated_z."""
    mode, items, half_w = edge_reader
    zs = []
    if mode == "split":
        for bid0, bid2 in items:
            y0 = data.xmat[bid0].reshape(3, 3)[:, 1]
            y2 = data.xmat[bid2].reshape(3, 3)[:, 1]
            p0 = data.xpos[bid0] - half_w * y0
            p2 = data.xpos[bid2] + half_w * y2
            zs.append(float(p0[2]))
            zs.append(float(p2[2]))
    else:
        for bid in items:
            y_axis = data.xmat[bid].reshape(3, 3)[:, 1]
            p0 = data.xpos[bid] - half_w * y_axis
            p2 = data.xpos[bid] + half_w * y_axis
            zs.append(float(p0[2]))
            zs.append(float(p2[2]))
    max_cm = (max(zs) - seated_z) * 100.0
    min_cm = (min(zs) - seated_z) * 100.0
    return max_cm, min_cm


def run_curriculum_setting(
    group: CurriculumGroup,
    setting: CurriculumSetting,
    policy,
    cfg,
    directory,
    wrist,
    hand,
    plan_checker,
    layout,
    sweeps: int,
    press_passes: int = 2,
    press_force: float = 35.0,
    default_friction: float = SLAB_TRAY_FRICTION,
    slab_model: str = "mix",
    router=None,
    skills=None,
    max_length: float | None = 0.18,
    record_out: Path | None = None,
    policy_label: str = "",
) -> dict:
    import g1_arms as g
    import press

    t0 = time.monotonic()
    effective_friction = setting.friction if setting.friction is not None else default_friction
    oh_cm = corner_overhang_cm(setting.along_cm, setting.across_cm, setting.yaw_deg)

    recorder = None
    if record_out is not None:
        from viz import mjrr

        record_out.parent.mkdir(parents=True, exist_ok=True)
        mjrr.start(application=f"singelarity_bench_{setting.setting_id}", out=record_out, spawn=False)
        recorder = mjrr.Recorder(fps=30).install()

    scene_fn, resolved = add_curriculum_scene(
        cfg, slab_model=slab_model, friction=effective_friction, filled_tray=setting.filled_tray
    )
    robot = g.SimRobot(directory, scene_fn, viewer=False, fingers=cfg.sim_fingers, face=cfg.face)
    robot.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    robot.model.opt.impratio = 10.0

    dims = json.loads((ASSETS / "dimensions.json").read_text())
    tray1_center = np.array([cfg.standoff + dims["outer_width"] / 2, cfg.shift])
    seated_z = cfg.rim_height - dims["cavity_depth"] / 2.0
    slab_id = robot.model.body("slab").id
    slab_q = robot.model.joint("slab_free").qposadr[0]
    edge_reader = _build_edge_readers(robot.model, dims)

    yaw_world = np.pi / 2 + np.radians(setting.yaw_deg)
    slab_xy = tray1_center + np.array([setting.across_cm / 100.0, -setting.along_cm / 100.0])
    robot.data.qpos[slab_q : slab_q + 7] = (
        *slab_xy,
        cfg.rim_height + dims["cavity_depth"] / 2 + 0.01,
        np.cos(yaw_world / 2),
        0.0,
        0.0,
        np.sin(yaw_world / 2),
    )
    mujoco.mj_forward(robot.model, robot.data)
    for _ in range(250):
        mujoco.mj_step(robot.model, robot.data)

    def read_pose():
        pos = robot.data.xpos[slab_id][:2] - tray1_center
        rot = robot.data.xmat[slab_id].reshape(3, 3)
        world_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        return float(-pos[1]), float(pos[0]), float(slab_policy.wrap(world_yaw - np.pi / 2))

    def edge_metrics():
        return measure_max_edge_cm(robot.model, robot.data, edge_reader, seated_z)

    player = g.Player(robot, wrist, speed=cfg.speed)
    rng = np.random.default_rng(0)
    aborts = 0
    sweeps_done = 0

    start_pose = read_pose()
    start_max_edge, _ = edge_metrics()
    pol_tag = f"[{policy_label}] " if policy_label else ""
    print(
        f"\n=== {pol_tag}[{group.group_id}/{group.tier_id}] {setting.setting_id} ({setting.code}) "
        f"start=({setting.along_cm:+.1f},{setting.across_cm:+.1f})cm yaw={setting.yaw_deg:+.1f}deg "
        f"overhang={oh_cm:+.1f}cm mu={effective_friction:.2f} filled_tray={setting.filled_tray} | "
        f"settled=({start_pose[0]*100:+.1f},{start_pose[1]*100:+.1f})cm yaw={np.degrees(start_pose[2]):+.1f}deg "
        f"max_edge={start_max_edge:+.1f}cm slab={resolved['slab_model']} ===",
        flush=True,
    )

    player.engage()
    try:
        player.move(layout["transit"], label="transit")
    except g.Abort as exc:
        aborts += 1
        print(f"  transit abort: {exc}", flush=True)
        player.release()
        if recorder is not None:
            recorder.finish()
        final_pose = read_pose()
        max_edge_cm, min_edge_cm = edge_metrics()
        return {
            "setting": setting.setting_id,
            "code": setting.code,
            "group": group.group_id,
            "tier": group.tier_id,
            "group_name": group.name,
            "start": [setting.along_cm, setting.across_cm, setting.yaw_deg],
            "start_settled_max_edge_cm": round(start_max_edge, 2),
            "overhang_cm": round(oh_cm, 2),
            "friction": effective_friction,
            "filled_tray": setting.filled_tray,
            "rig_setup": setting.rig_setup,
            "aligned": False,
            "seated": False,
            "passed": False,
            "max_edge_cm": round(max_edge_cm, 2),
            "min_edge_cm": round(min_edge_cm, 2),
            "sweeps": 0,
            "aborts": aborts,
            "final_pose": [
                round(final_pose[0] * 100.0, 2),
                round(final_pose[1] * 100.0, 2),
                round(float(np.degrees(final_pose[2])), 2),
            ],
            "elapsed_s": round(time.monotonic() - t0, 2),
            "slab_model": resolved["slab_model"],
        }

    prev_pose, last_act = None, np.zeros(4, dtype=np.float32)
    aligned = False
    consecutive_aborts = 0
    recent_sweeps: list[dict] = []

    for k in range(1, sweeps + 1):
        pose = read_pose()
        cur_max_edge, cur_min_edge = edge_metrics()
        if (
            -5.0 <= cur_max_edge <= SEATED_MAX_EDGE_CM
            and cur_min_edge > -10.0
            and abs(pose[0]) < 0.25
            and abs(pose[1]) < 0.25
        ):
            print(f"sweep {k}: slab already seated (max_edge={cur_max_edge:+.1f}cm)!", flush=True)
            aligned = True
            break

        is_ready = slab_policy.ready_to_press(pose[:2], pose[2])
        active_pol = policy
        use_sample = False
        skill_label = ""

        if router is not None and skills is not None:
            state = {
                "along_cm": pose[0] * 100.0,
                "across_cm": pose[1] * 100.0,
                "yaw_deg": float(np.degrees(pose[2])),
                "ready_to_press": is_ready,
                "sweeps_used": k - 1,
                "max_sweeps": sweeps,
                "consecutive_aborts": consecutive_aborts,
                "adjacent_tray_filled": setting.filled_tray,
                "recent_sweeps": recent_sweeps[-3:],
            }
            dec = router.route(state)
            print(
                f"  [router:{dec.source}] skill={dec.skill} conf={dec.confidence:.2f} "
                f"qual={dec.alignment_quality} sample={dec.use_stochastic_sample}",
                flush=True,
            )
            if dec.skill == "finish_press" and is_ready:
                print(f"sweep {k}: router -> finish_press!", flush=True)
                aligned = True
                break
            if dec.skill == "abort":
                print(f"sweep {k}: router -> abort ({dec.reason})", flush=True)
                break
            if dec.skill == "recover_hover":
                try:
                    player.target = player.robot.state()[0].copy()
                    player.move([layout["transit"][-1]], label="recover")
                except g.Abort:
                    aborts += 1
                    consecutive_aborts += 1
                continue

            dep_dir = str(REPO / "deployment")
            if dep_dir not in sys.path:
                sys.path.insert(0, dep_dir)
            from policies.router import PRIMITIVE_SKILLS

            if dec.skill in PRIMITIVE_SKILLS:
                from sim.motion_primitives import execute_primitive

                print(f"sweep {k}: [primitive:{dec.skill}] executing physical G1 primitive...", flush=True)
                sweeps_done += 1
                try:
                    pres = execute_primitive(dec.skill, player, hand, plan_checker, cfg, layout, pose, rng=rng)
                    after = read_pose()
                    consecutive_aborts = 0
                    recent_sweeps.append(
                        {
                            "skill": dec.skill,
                            "delta_along_cm": round((after[0] - pose[0]) * 100.0, 2),
                            "delta_across_cm": round((after[1] - pose[1]) * 100.0, 2),
                            "delta_yaw_deg": round(float(np.degrees(after[2] - pose[2])), 2),
                            "covered_cm": float(pres.get("covered_cm", 0.0)),
                            "stopped": pres.get("stopped"),
                        }
                    )
                    print(
                        f"  primitive {dec.skill} done -> pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm "
                        f"yaw={np.degrees(after[2]):+.1f}deg",
                        flush=True,
                    )
                except g.Abort as exc:
                    aborts += 1
                    consecutive_aborts += 1
                    recent_sweeps.append(
                        {"skill": dec.skill, "delta_along_cm": 0.0, "delta_across_cm": 0.0, "stopped": str(exc)}
                    )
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

        hist = (
            (np.zeros(4), np.zeros(2), 0.0)
            if prev_pose is None
            else (last_act, np.array(pose[:2]) - np.array(prev_pose[:2]), pose[2] - prev_pose[2])
        )
        ch_now = measure_corner_heights_cm(robot.model, robot.data, edge_reader, seated_z, tray1_center)
        corners_m = (ch_now["near_L"] / 100.0, ch_now["near_R"] / 100.0, ch_now["far_L"] / 100.0, ch_now["far_R"] / 100.0)
        choice = slab_policy.decide(
            active_pol,
            *pose,
            sweeps_left=1.0 - (k - 1) / float(max(sweeps, 1)),
            sample=use_sample,
            history=hist,
            max_length=max_length,
            corner_heights=corners_m,
        )
        if "x" in choice:
            sweep = (choice["x"], choice["y"], choice["height_above_rim"], choice["heading"], choice["length"])
            use_bimanual = bool(choice.get("bimanual", False))
            on_top = bool(choice.get("on_top", False))
            sweep_grip = None
        else:
            best = max(
                choice["sweeps"],
                key=lambda s: float(np.hypot(s.get("length", 0.0), float(s.get("z_end", s["height_above_rim"])) - float(s.get("z_start", s["height_above_rim"])))),
            )
            if "z_end" in best:
                sweep = (
                    best["x"],
                    best["y"],
                    best["height_above_rim"],
                    best["heading"],
                    best["length"],
                    float(np.clip(best["z_end"], -0.02, 0.14)),
                )
            else:
                sweep = (best["x"], best["y"], best["height_above_rim"], best["heading"], best["length"])
            use_bimanual = False
            on_top = bool(best.get("on_top", False))
            sweep_grip = best.get("grip", None)

        kind = ("two-hand " if use_bimanual else "") + ("drag" if on_top else "push")
        grip_str = f" grip={sweep_grip:.2f}" if ("sweep_grip" in locals() and sweep_grip is not None) else ""
        print(
            f"sweep {k}: {skill_label}{kind} start=({sweep[0]:+.2f},{sweep[1]:+.2f}) len={sweep[4]*100:.1f}cm{grip_str}",
            flush=True,
        )
        sweeps_done += 1
        try:
            planner = press.plan_bimanual_sweep if use_bimanual else press.plan_sweep
            planned = planner(hand, plan_checker, cfg, layout, sweep, rng)
            if "sweep_grip" in locals() and sweep_grip is not None:
                planned["grip"] = float(sweep_grip)
            res = press.run_sweep(player, hand, cfg, planned)
            after = read_pose()
            consecutive_aborts = 0
            recent_sweeps.append(
                {
                    "skill": skill_label.strip("[] ") or "default",
                    "delta_along_cm": round((after[0] - pose[0]) * 100.0, 2),
                    "delta_across_cm": round((after[1] - pose[1]) * 100.0, 2),
                    "delta_yaw_deg": round(float(np.degrees(after[2] - pose[2])), 2),
                    "covered_cm": res["covered_cm"],
                    "stopped": res["stopped"],
                }
            )
            print(
                f"  G1 {res['side']} covered={res['covered_cm']}cm stopped={res['stopped']} -> "
                f"pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm yaw={np.degrees(after[2]):+.1f}deg",
                flush=True,
            )
        except g.Abort as exc:
            aborts += 1
            consecutive_aborts += 1
            recent_sweeps.append(
                {
                    "skill": skill_label.strip("[] ") or "default",
                    "delta_along_cm": 0.0,
                    "delta_across_cm": 0.0,
                    "stopped": str(exc),
                }
            )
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

    cur_max_edge, cur_min_edge = edge_metrics()
    already_seated = -5.0 <= cur_max_edge <= SEATED_MAX_EDGE_CM and cur_min_edge > -10.0

    if aligned and not already_seated and press_passes > 0:
        print(f"Running {press_passes}x G1 finishing press pass (force={press_force:.0f}N)...", flush=True)
        press_layout = {**layout, "transit": [layout["transit"][-1]]}
        for p_idx in range(press_passes):
            try:
                press_results = press.run_pass(
                    player, wrist, cfg, press_layout, pause=lambda _: None, limit=press_force, hold=cfg.hold
                )
                after = read_pose()
                after_edge, _ = edge_metrics()
                print(
                    f"  pass {p_idx + 1} done ({len(press_results)} pts) -> "
                    f"pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm yaw={np.degrees(after[2]):+.1f}deg "
                    f"max_edge={after_edge:+.1f}cm",
                    flush=True,
                )
                if after_edge <= group.max_edge_pass_cm:
                    break
                # Stage 2 (3D closed-loop corner press): read 4-quadrant heights (z_near_L, z_near_R,
                # z_far_L, z_far_R) and target the exact highest popped region up to 2 iterations.
                try:
                    from sim.motion_primitives import bimanual_pull_back, top_taps
                    for _c_it in range(2):
                        ch = measure_corner_heights_cm(robot.model, robot.data, edge_reader, seated_z, tray1_center)
                        if ch["max_edge_cm"] <= group.max_edge_pass_cm:
                            break
                        near_max = max(ch["near_L"], ch["near_R"])
                        far_max = max(ch["far_L"], ch["far_R"])
                        left_min = min(ch["near_L"], ch["far_L"])
                        right_min = min(ch["near_R"], ch["far_R"])
                        left_max = max(ch["near_L"], ch["far_L"])
                        right_max = max(ch["near_R"], ch["far_R"])
                        cur_pose = read_pose()
                        # Case A (End-rail perch): one full end is perched (+5cm+) while the opposite half is seated (<2cm).
                        # Pull sideways toward the seated half so the perched tip drops off the ±60cm end rail!
                        if left_min > 5.0 and right_max < 2.5:
                            try:
                                # Left tip (+along) perched -> drag in -along (heading = 0 -> +x = robot's right = -along in tray)
                                sw = press.plan_sweep(
                                    hand, plan_checker, cfg, layout,
                                    (-0.22, -0.44, sp.DEPTH - 0.015, 0.0, 0.10), rng, on_top=True,
                                )
                                press.run_sweep(player, hand, cfg, sw)
                            except g.Abort:
                                pass
                            ch = measure_corner_heights_cm(robot.model, robot.data, edge_reader, seated_z, tray1_center)
                        elif right_min > 5.0 and left_max < 2.5:
                            try:
                                # Right tip (-along) perched -> drag in +along (heading = pi -> -x = robot's left)
                                sw = press.plan_sweep(
                                    hand, plan_checker, cfg, layout,
                                    (0.22, -0.44, sp.DEPTH - 0.015, float(np.pi), 0.10), rng, on_top=True,
                                )
                                press.run_sweep(player, hand, cfg, sw)
                            except g.Abort:
                                pass
                            ch = measure_corner_heights_cm(robot.model, robot.data, edge_reader, seated_z, tray1_center)
                        # Case B (Far-rail seesaw): far edge hung while near edge is down -> nudge toward robot.
                        elif far_max > near_max + 3.0 and cur_pose[1] >= -0.005:
                            try:
                                bimanual_pull_back(player, hand, plan_checker, cfg, layout, across_m=0.02, length=0.06, rng=rng)
                            except g.Abort:
                                pass
                            ch = measure_corner_heights_cm(robot.model, robot.data, edge_reader, seated_z, tray1_center)
                        top_taps(
                            player, hand, plan_checker, cfg, layout,
                            points=(ch["peak_along_m"],), taps=2, tap_depth=0.10,
                            rng=rng, inward=ch["peak_inward_m"],
                        )
                    after = read_pose()
                    ch_after = measure_corner_heights_cm(robot.model, robot.data, edge_reader, seated_z, tray1_center)
                    after_edge = ch_after["max_edge_cm"]
                    print(
                        f"  3D corner-press done -> corners=(nL:{ch_after['near_L']:+.1f}, nR:{ch_after['near_R']:+.1f}, "
                        f"fL:{ch_after['far_L']:+.1f}, fR:{ch_after['far_R']:+.1f})cm max_edge={after_edge:+.1f}cm",
                        flush=True,
                    )
                    if after_edge <= group.max_edge_pass_cm:
                        break
                except g.Abort as exc:
                    aborts += 1
                    print(f"  3D corner-press abort: {exc}", flush=True)
            except g.Abort as exc:
                aborts += 1
                print(f"  finishing press abort: {exc}", flush=True)
                break

    # Brief settle after final action so edge measurement reflects static rest.
    for _ in range(150):
        mujoco.mj_step(robot.model, robot.data)

    player.release()
    if recorder is not None:
        recorder.finish()
        print(f"Recorded benchmark episode -> {record_out}", flush=True)

    final_pose = read_pose()
    max_edge_cm, min_edge_cm = edge_metrics()
    in_cavity_xy = abs(final_pose[0]) < 0.25 and abs(final_pose[1]) < 0.25
    seated = bool(in_cavity_xy and -5.0 <= max_edge_cm <= SEATED_MAX_EDGE_CM and min_edge_cm > -10.0)
    passed = bool(
        in_cavity_xy
        and -5.0 <= max_edge_cm <= group.max_edge_pass_cm
        and min_edge_cm > -10.0
        and (not group.require_zero_aborts or aborts == 0)
    )

    return {
        "setting": setting.setting_id,
        "code": setting.code,
        "group": group.group_id,
        "tier": group.tier_id,
        "group_name": group.name,
        "start": [setting.along_cm, setting.across_cm, setting.yaw_deg],
        "start_settled_max_edge_cm": round(start_max_edge, 2),
        "overhang_cm": round(oh_cm, 2),
        "friction": effective_friction,
        "filled_tray": setting.filled_tray,
        "rig_setup": setting.rig_setup,
        "aligned": bool(aligned or seated),
        "seated": seated,
        "passed": passed,
        "max_edge_cm": round(max_edge_cm, 2),
        "min_edge_cm": round(min_edge_cm, 2),
        "sweeps": sweeps_done,
        "aborts": aborts,
        "final_pose": [
            round(final_pose[0] * 100.0, 2),
            round(final_pose[1] * 100.0, 2),
            round(float(np.degrees(final_pose[2])), 2),
        ],
        "elapsed_s": round(time.monotonic() - t0, 2),
        "slab_model": resolved["slab_model"],
    }


def _groups_in_order(selected_pairs: list[tuple[CurriculumGroup, CurriculumSetting]]) -> list[CurriculumGroup]:
    groups: list[CurriculumGroup] = []
    for g, _ in selected_pairs:
        if g not in groups:
            groups.append(g)
    return groups


def summarize_groups(
    results: list[dict],
    selected_pairs: list[tuple[CurriculumGroup, CurriculumSetting]],
) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for grp in _groups_in_order(selected_pairs):
        g_res = [r for r in results if r["group"] == grp.group_id]
        n = len(g_res)
        n_pass = sum(1 for r in g_res if r["passed"])
        n_seated = sum(1 for r in g_res if r["seated"])
        n_aligned = sum(1 for r in g_res if r["aligned"])
        mean_edge = float(np.mean([r["max_edge_cm"] for r in g_res])) if n else 0.0
        mean_sweeps = float(np.mean([r["sweeps"] for r in g_res])) if n else 0.0
        total_aborts = sum(int(r["aborts"]) for r in g_res)
        summary[grp.group_id] = {
            "tier": grp.tier_id,
            "name": grp.name,
            "passed": n_pass,
            "seated": n_seated,
            "aligned": n_aligned,
            "total": n,
            "pass_pct": round(100.0 * n_pass / n, 1) if n else 0.0,
            "aligned_pct": round(100.0 * n_aligned / n, 1) if n else 0.0,
            "seated_pct": round(100.0 * n_seated / n, 1) if n else 0.0,
            "mean_max_edge_cm": round(mean_edge, 2),
            "mean_sweeps": round(mean_sweeps, 2),
            "total_aborts": total_aborts,
        }
    return summary


def format_primitive_scorecard(
    results: list[dict],
    selected_pairs: list[tuple[CurriculumGroup, CurriculumSetting]],
    meta: dict,
    policy_title: str | None = None,
) -> str:
    """Format the Per-Primitive Pass Rate Markdown table."""
    groups_present = _groups_in_order(selected_pairs)
    gsum = summarize_groups(results, selected_pairs)
    title = f"### 5-Primitive Statistical Benchmark Scorecard — `{policy_title}`" if policy_title else "### 5-Primitive Statistical Benchmark Scorecard"
    lines = [
        title,
        "",
        f"- **Policy**: `{meta['policy']}` | **Router**: `{meta['router']}`"
        + (" (+primitives)" if meta["with_primitives"] else ""),
        f"- **Suite**: `per_category={meta['per_category']}`, `seed={meta['seed']}`, `total_starts={len(results)}`",
        f"- **Contact**: `face={meta['face']}`, `sweep_contact={meta['sweep_contact']:+.2f} m`, "
        f"`press_force={meta['press_force']:.1f} N`, `max_length={meta['max_length']:.2f} m`, "
        f"`slab_model={meta['slab_model']}`",
        "",
        "| Category | Pass Rate | Aligned % | Seated % | Mean `max_edge_cm` | Mean Sweeps | Total Aborts |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for grp in groups_present:
        s = gsum[grp.group_id]
        lines.append(
            f"| `{grp.tier_id}` | **{s['passed']}/{s['total']} ({s['pass_pct']:.0f}%)** | "
            f"{s['aligned_pct']:.0f}% | {s['seated_pct']:.0f}% | "
            f"{s['mean_max_edge_cm']:+.2f} | {s['mean_sweeps']:.1f} | {s['total_aborts']} |"
        )

    n_all = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    n_al = sum(1 for r in results if r["aligned"])
    n_seat = sum(1 for r in results if r["seated"])
    mean_edge = float(np.mean([r["max_edge_cm"] for r in results])) if n_all else 0.0
    mean_sweeps = float(np.mean([r["sweeps"] for r in results])) if n_all else 0.0
    tot_aborts = sum(int(r["aborts"]) for r in results)
    pass_pct = (100.0 * n_pass / n_all) if n_all else 0.0
    al_pct = (100.0 * n_al / n_all) if n_all else 0.0
    seat_pct = (100.0 * n_seat / n_all) if n_all else 0.0
    lines.append(
        f"| **OVERALL** | **{n_pass}/{n_all} ({pass_pct:.0f}%)** | "
        f"**{al_pct:.0f}%** | **{seat_pct:.0f}%** | "
        f"**{mean_edge:+.2f}** | **{mean_sweeps:.1f}** | **{tot_aborts}** |"
    )
    return "\n".join(lines)


def format_markdown_scorecard(
    results: list[dict],
    selected_pairs: list[tuple[CurriculumGroup, CurriculumSetting]],
    meta: dict,
) -> str:
    n_total = len(selected_pairs)
    lines = [
        f"### Full-G1 Evaluation Curriculum Scorecard ({n_total} settings)",
        "",
        f"- **Policy**: `{meta['policy']}` | **Router**: `{meta['router']}`"
        + (" (+primitives)" if meta["with_primitives"] else ""),
        f"- **Contact**: `face={meta['face']}`, `sweep_contact={meta['sweep_contact']:+.2f} m`, "
        f"`press_force={meta['press_force']:.1f} N`, `max_length={meta['max_length']:.2f} m`, "
        f"`slab_model={meta['slab_model']}`",
        "",
        "| Setting | Group | Aligned | Seated | `max_edge_cm` | Sweeps | Aborts | Final Pose `(along, across, yaw)` |",
        "| --- | :---: | :---: | :---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        fp = r["final_pose"]
        pose_str = f"({fp[0]:+.1f} cm, {fp[1]:+.1f} cm, {fp[2]:+.1f}°)"
        aligned_str = "PASS" if r["aligned"] else "FAIL"
        seated_str = "PASS" if r["seated"] else "FAIL"
        setting_str = f"`{r['setting']}` (`{r['code']}`)"
        group_str = f"`{r['group']}`/`{r['tier']}`"
        lines.append(
            f"| {setting_str} | {group_str} | {aligned_str} | {seated_str} | "
            f"{r['max_edge_cm']:+.2f} | {r['sweeps']} | {r['aborts']} | {pose_str} |"
        )

    lines.extend(["", "**Per-Group Pass Summary**", ""])
    groups_present = _groups_in_order(selected_pairs)
    total_passed = 0
    total_cases = 0
    for grp in groups_present:
        g_res = [r for r in results if r["group"] == grp.group_id]
        n_pass = sum(1 for r in g_res if r["passed"])
        n_seated = sum(1 for r in g_res if r["seated"])
        n_aligned = sum(1 for r in g_res if r["aligned"])
        total_passed += n_pass
        total_cases += len(g_res)
        rule = f"max_edge <= {grp.max_edge_pass_cm:.1f} cm" + (", 0 aborts" if grp.require_zero_aborts else "")
        lines.append(
            f"- **{grp.name}** (`{grp.tier_id}`): **{n_pass}/{len(g_res)}** passed "
            f"(aligned {n_aligned}/{len(g_res)}, seated {n_seated}/{len(g_res)}; rule: {rule})"
        )

    pct = (100.0 * total_passed / total_cases) if total_cases else 0.0
    lines.append(f"- **Overall**: **{total_passed}/{total_cases}** ({pct:.0f}%)")
    return "\n".join(lines)


def format_head_to_head_markdown(
    per_policy: list[dict],
    selected_pairs: list[tuple[CurriculumGroup, CurriculumSetting]],
    meta: dict,
) -> str:
    """Format a head-to-head multi-policy comparison matrix Markdown table."""
    groups_present = _groups_in_order(selected_pairs)
    labels = [p["label"] for p in per_policy]
    mode_desc = (
        f"5-Primitive Suite (`per_category={meta['per_category']}`, `seed={meta['seed']}`, `{len(selected_pairs)}` starts)"
        if meta["mode"] == "primitive_suite"
        else f"Rig-Card Curriculum (`{len(selected_pairs)}` settings)"
    )

    lines = [
        "### Head-to-Head Multi-Policy Benchmark Matrix",
        "",
        f"- **Suite**: {mode_desc}",
        f"- **Router**: `{meta['router']}`" + (" (+primitives)" if meta["with_primitives"] else "")
        + f" | **Contact**: `face={meta['face']}`, `sweep_contact={meta['sweep_contact']:+.2f} m`, "
        + f"`press_force={meta['press_force']:.1f} N`, `slab_model={meta['slab_model']}`",
        "",
        "| Category | " + " | ".join(f"`{lbl}`" for lbl in labels) + " |",
        "| --- | " + " | ".join(":---:" for _ in labels) + " |",
    ]

    for grp in groups_present:
        row_label = f"`{grp.tier_id}`" if meta["mode"] == "primitive_suite" else f"`{grp.group_id}` (`{grp.tier_id}`)"
        cells = []
        for p in per_policy:
            s = p["group_summary"][grp.group_id]
            cells.append(f"{s['passed']}/{s['total']} ({s['pass_pct']:.0f}%)")
        lines.append(f"| {row_label} | " + " | ".join(cells) + " |")

    overall_cells = []
    for p in per_policy:
        ov = p["overall"]
        pct = (100.0 * ov["passed"] / ov["total"]) if ov["total"] else 0.0
        overall_cells.append(f"**{ov['passed']}/{ov['total']} ({pct:.0f}%)**")
    lines.append("| **OVERALL** | " + " | ".join(overall_cells) + " |")

    # Secondary summary table: overall metrics per policy
    lines.extend(
        [
            "",
            "| Policy | Pass Rate | Aligned % | Seated % | Mean `max_edge_cm` | Mean Sweeps | Total Aborts |",
            "| --- | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for p in per_policy:
        ov = p["overall"]
        n = ov["total"]
        pass_pct = (100.0 * ov["passed"] / n) if n else 0.0
        al_pct = (100.0 * ov["aligned"] / n) if n else 0.0
        seat_pct = (100.0 * ov["seated"] / n) if n else 0.0
        lines.append(
            f"| `{p['label']}` | **{ov['passed']}/{n} ({pass_pct:.0f}%)** | "
            f"{al_pct:.0f}% | {seat_pct:.0f}% | "
            f"{ov['mean_max_edge_cm']:+.2f} | {ov['mean_sweeps']:.1f} | {ov['total_aborts']} |"
        )
    return "\n".join(lines)


def _policy_labels(paths: list[Path]) -> list[str]:
    stems = [p.stem for p in paths]
    counts: dict[str, int] = {}
    for s in stems:
        counts[s] = counts.get(s, 0) + 1
    labels = []
    for p in paths:
        if counts[p.stem] > 1:
            labels.append(f"{p.parent.name}/{p.stem}")
        else:
            labels.append(p.stem)
    return labels


def _resolve_policy_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO / path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Full-G1 Evaluation Benchmark Runner (5-Primitive Statistical Suite + S01-S21 Rig-Card)"
    )
    parser.add_argument(
        "--rig-card",
        "--list",
        dest="rig_card",
        action="store_true",
        help="Print the 21-setting physical tape-mark placement guide for the real Unitree G1 and exit",
    )
    parser.add_argument(
        "--list-primitives",
        action="store_true",
        help="Print a summary table of the 5 primitive benchmark categories + sample poses and exit",
    )
    parser.add_argument(
        "--primitive-suite",
        action="store_true",
        help="Run the 5-Primitive Statistical Benchmark Suite (P1_push_down..P5_turn_pull_push)",
    )
    parser.add_argument(
        "--primitives",
        type=str,
        default=None,
        help="Comma-separated primitive subset (e.g. P1,P2 or P1_push_down,P3_turn_align); implies --primitive-suite",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=DEFAULT_PER_CATEGORY,
        help=f"Deterministic starts per primitive category (default: {DEFAULT_PER_CATEGORY}, recommended 10-20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_PRIMITIVE_SEED,
        help=f"Deterministic generator seed for --primitive-suite (default: {DEFAULT_PRIMITIVE_SEED})",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Single trained .npz or .zip policy (defaults to deployment/slab.json)",
    )
    parser.add_argument(
        "--policies",
        type=Path,
        nargs="+",
        default=None,
        help="Two or more policies for head-to-head comparison matrix on the exact same starts",
    )
    parser.add_argument("--max-length", type=float, default=0.18, help="Sweep length cap (m)")
    parser.add_argument("--router", choices=("none", "heuristic", "decisions"), default="heuristic", help="Skill router mode")
    parser.add_argument("--with-primitives", action="store_true", help="Enable G1 motion primitives in the router")
    parser.add_argument("--face", choices=("back", "palm"), default="back", help="Hand contact face (default: back)")
    parser.add_argument("--sweep-contact", type=float, default=-0.02, help="Sweep contact offset along hand (m)")
    parser.add_argument("--press-force", type=float, default=35.0, help="Finishing press force limit (N)")
    parser.add_argument("--tiers", type=str, default="all", help="Comma-separated curriculum groups/tiers (e.g. A,B,C or L1,L2) or 'all'")
    parser.add_argument("--settings", type=str, default=None, help="Comma-separated setting IDs or ranges (e.g. S01,S02,S04,S07,S11)")
    parser.add_argument("--sweeps", type=int, default=12, help="Max alignment sweeps per setting")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON scorecard path")
    parser.add_argument("--record-dir", type=Path, default=None, help="Optional directory to save per-setting .rrd recordings")
    parser.add_argument("--model-dir", default=".build/palm-upload/inspire-hand-dfq", help="G1 + Inspire hand model directory")
    parser.add_argument("--press-passes", type=int, default=2, help="Max finishing press passes when aligned")
    parser.add_argument("--overpress", type=float, default=0.02, help="Finishing press depth below rim (m)")
    parser.add_argument("--inward", type=float, default=0.06, help="Finishing press inward distance from near inner face (m)")
    parser.add_argument("--friction", type=float, default=SLAB_TRAY_FRICTION, help="Default tray timber friction mu")
    parser.add_argument("--sim-fingers", type=float, default=None, help="Simulated finger curl (default: 1.4 for back, 0.35 for palm)")
    parser.add_argument("--slab-model", type=str, default="mix", help="Deformable slab model ('biaxial-firm' default, or 'mix')")
    args = parser.parse_args(argv)

    if args.rig_card:
        print(format_rig_card_markdown(default_friction=args.friction))
        return 0
    if args.list_primitives:
        print(
            format_primitives_markdown(
                per_category=args.per_category,
                seed=args.seed,
                primitives_spec=args.primitives,
            )
        )
        return 0

    import g1_arms as g
    import press

    slab_cfg_path = REPO / "deployment/slab.json"
    slab_cfg = json.loads(slab_cfg_path.read_text()) if slab_cfg_path.is_file() else {}

    policy_paths: list[Path] = []
    if args.policies:
        policy_paths.extend(_resolve_policy_path(p) for p in args.policies)
    if args.policy:
        resolved_single = _resolve_policy_path(args.policy)
        if resolved_single not in policy_paths:
            policy_paths.append(resolved_single)
    if not policy_paths:
        if "policy" in slab_cfg:
            policy_paths.append(REPO / slab_cfg["policy"])
        else:
            parser.error("pass --policy or --policies, or define 'policy' in deployment/slab.json")

    use_primitive_suite = bool(args.primitive_suite or args.primitives)
    if use_primitive_suite:
        selected_pairs = select_primitive_cases(
            per_category=args.per_category,
            seed=args.seed,
            primitives_spec=args.primitives,
        )
    else:
        selected_pairs = select_cases(args.tiers, args.settings)

    sim_fingers = args.sim_fingers if args.sim_fingers is not None else (1.4 if args.face == "back" else 0.35)
    fingers_up = ("0", "15") if args.face == "back" else ("-15", "5")

    cfg = press.parse(
        [
            "sweep",
            "--face",
            args.face,
            "--sweep-contact",
            str(args.sweep_contact),
            "--fingers-up-deg",
            fingers_up[0],
            fingers_up[1],
            "--sim-fingers",
            str(sim_fingers),
            "--model-dir",
            args.model_dir,
            "--overpress",
            str(args.overpress),
            "--inward",
            str(args.inward),
            "--force",
            str(args.press_force),
        ]
    )
    directory = g.model_directory(cfg.model_dir)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)

    plan_checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(wrist, plan_checker, cfg)
    if layout is None:
        raise SystemExit("no clear transit layout")

    router = None
    skills = None
    if args.router != "none":
        dep_dir = str(REPO / "deployment")
        if dep_dir not in sys.path:
            sys.path.insert(0, dep_dir)
        from policies.router import PRIMITIVE_SKILLS, build_router

        skills = {
            name: slab_policy.load_policy(str(REPO / path))
            for name, path in slab_cfg.get("skills", {}).items()
            if (REPO / path).is_file()
        }
        avail = list(skills.keys()) + (list(PRIMITIVE_SKILLS) if args.with_primitives else [])
        router = build_router({"router": {"mode": args.router, "timeout_s": 3.0}}, avail)

    labels = _policy_labels(policy_paths)
    multi_policy = len(policy_paths) > 1
    per_policy_runs: list[dict] = []

    for pol_path, label in zip(policy_paths, labels):
        policy = slab_policy.load_policy(str(pol_path))
        run_skills = dict(skills) if skills is not None else None
        if run_skills is not None:
            run_skills["align_front"] = policy
        results: list[dict] = []
        for grp, setting in selected_pairs:
            if args.record_dir is not None:
                rec_dir = (args.record_dir / label) if multi_policy else args.record_dir
                rec_path = rec_dir / f"{grp.group_id}_{setting.setting_id}_{setting.code}.rrd"
            else:
                rec_path = None
            res = run_curriculum_setting(
                group=grp,
                setting=setting,
                policy=policy,
                cfg=cfg,
                directory=directory,
                wrist=wrist,
                hand=hand,
                plan_checker=plan_checker,
                layout=layout,
                sweeps=args.sweeps,
                press_passes=args.press_passes,
                press_force=args.press_force,
                default_friction=args.friction,
                slab_model=args.slab_model,
                router=router,
                skills=run_skills,
                max_length=args.max_length,
                record_out=rec_path,
                policy_label=label if multi_policy else "",
            )
            results.append(res)

        gsum = summarize_groups(results, selected_pairs)
        n_all = len(results)
        overall = {
            "passed": sum(1 for r in results if r["passed"]),
            "seated": sum(1 for r in results if r["seated"]),
            "aligned": sum(1 for r in results if r["aligned"]),
            "total": n_all,
            "mean_max_edge_cm": round(float(np.mean([r["max_edge_cm"] for r in results])), 2) if n_all else 0.0,
            "mean_sweeps": round(float(np.mean([r["sweeps"] for r in results])), 2) if n_all else 0.0,
            "total_aborts": sum(int(r["aborts"]) for r in results),
        }
        pol_rel = str(pol_path.relative_to(REPO)) if pol_path.is_relative_to(REPO) else str(pol_path)
        per_policy_runs.append(
            {
                "label": label,
                "policy": pol_rel,
                "group_summary": gsum,
                "overall": overall,
                "results": results,
            }
        )

    resolved_model = (
        per_policy_runs[0]["results"][0]["slab_model"]
        if per_policy_runs and per_policy_runs[0]["results"]
        else args.slab_model
    )
    meta = {
        "mode": "primitive_suite" if use_primitive_suite else "curriculum",
        "policy": per_policy_runs[0]["policy"],
        "policies": [p["policy"] for p in per_policy_runs],
        "router": args.router,
        "with_primitives": bool(args.with_primitives),
        "face": args.face,
        "sweep_contact": args.sweep_contact,
        "press_force": args.press_force,
        "max_length": args.max_length,
        "sweeps": args.sweeps,
        "per_category": args.per_category if use_primitive_suite else None,
        "seed": args.seed if use_primitive_suite else None,
        "slab_model": resolved_model,
        "settings": [s.setting_id for _, s in selected_pairs],
    }

    if multi_policy:
        scorecard_md = format_head_to_head_markdown(per_policy_runs, selected_pairs, meta)
        payload = {
            "meta": meta,
            "per_policy": per_policy_runs,
            "markdown": scorecard_md,
        }
    else:
        run0 = per_policy_runs[0]
        if use_primitive_suite:
            scorecard_md = format_primitive_scorecard(run0["results"], selected_pairs, meta)
        else:
            scorecard_md = format_markdown_scorecard(run0["results"], selected_pairs, meta)
        payload = {
            "meta": meta,
            "group_summary": run0["group_summary"],
            "overall": run0["overall"],
            "results": run0["results"],
            "markdown": scorecard_md,
        }

    print("\n" + scorecard_md + "\n", flush=True)

    default_json = (
        REPO / "runs/benchmark_scorecard.json"
        if (use_primitive_suite or multi_policy)
        else REPO / "runs/curriculum_scorecard.json"
    )
    out_json = args.out_json if args.out_json is not None else default_json
    if not out_json.is_absolute():
        out_json = REPO / out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote benchmark scorecard JSON -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

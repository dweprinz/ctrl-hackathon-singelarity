"""Physically grounded Unitree G1 manipulation primitives and synthetic reference-motion generator.

Implements four modular primitives on the calibrated `biaxial-firm` deformable batt (mu = 1.38):
  1. couple_turn      -- Counter-moving bimanual yaw couple (left +y / right -y for CW, reversed for CCW)
  2. scoop_lift_slide -- Low under-edge cup/scoop with slightly opened fingers, lift, slide, gentle set-down
  3. top_taps         -- Quick vertical palm taps on top of the batt to settle and flatten incrementally
  4. flatten_press    -- Broad-palm/forearm flattening press pass (press.run_pass from hover)

Also provides `generate_synthetic_demos(out_path)` writing `synthetic_primitives.jsonl` in the exact
schema consumed by `tools/reference_motion.py` (`load_demos`, `bc-train`, `AMPWrapper`), tagged with
`"source": "synthetic_primitives_v1"` so it can be cleanly swapped out once human demos arrive.

Examples:
    .venv/bin/python -m sim.motion_primitives --generate-demos assets/reference_motions/synthetic_primitives.jsonl
    .venv/bin/python -m sim.motion_primitives --demo --out runs/rerun/synthetic-primitives-demo.rrd
"""

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import g1_arms as g  # noqa: E402
import press  # noqa: E402
import slab_policy as sp  # noqa: E402
from sim.level_b_eval import add_level_b_scene  # noqa: E402
from sim.panel_scene import ASSETS, SLAB_TRAY_FRICTION  # noqa: E402

SYNTHETIC_SOURCE = "synthetic_primitives_v1"
OPEN_SCOOP_FINGERS = 0.45  # Inspire hand finger motor target: 0 = open, 1.7 = closed


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _slab_xy_to_tray(x, y):
    """Convert slab_policy (x, y) in the two-tray block frame to press.py (along, inward)."""
    along = -float(x)
    inward = float(y) + press.BLOCK_HALF_WIDTH - press.TRAY["rim_width"]
    return along, inward


def _set_hand_fingers(player, side, value, thumb_pitch=None, thumb_yaw=None, hold_s=0.0, gain=None):
    """Set all 6 Inspire hand finger targets in simulation and optionally hold so physics actuates them."""
    robot = getattr(player, "robot", None)
    model = getattr(robot, "model", None)
    data = getattr(robot, "data", None)
    if model is None or data is None:
        return
    finger_val = float(np.clip(value, 0.0, 1.7))
    t_pitch = float(np.clip(finger_val * 0.40 if thumb_pitch is None else thumb_pitch, -0.1, 0.6))
    t_yaw = float(np.clip(finger_val * 0.70 if thumb_yaw is None else thumb_yaw, -0.1, 1.3))
    targets = {
        "thumb_proximal_yaw": t_yaw,
        "thumb_proximal_pitch": t_pitch,
        "index_proximal": finger_val,
        "middle_proximal": finger_val,
        "ring_proximal": finger_val,
        "pinky_proximal": finger_val,
    }
    sides = ("left", "right") if side == "both" else (side,)
    for s in sides:
        prefix = "L" if s == "left" else "R"
        for motor in g.FINGER_MOTORS:
            try:
                act_id = model.actuator(f"{prefix}_{motor}").id
                data.ctrl[act_id] = targets[motor]
            except KeyError:
                pass
    if hold_s and hold_s > 0.0:
        player.hold(float(hold_s), label="grip", gain=gain)


def _combine_bimanual_paths(q_left_list, q_right_list, ready, checker):
    """Merge independent left/right arm trajectories (waist fixed) and verify combined clearance."""
    n = max(len(q_left_list), len(q_right_list))
    out = []
    for i in range(n):
        ql = q_left_list[min(i, len(q_left_list) - 1)]
        qr = q_right_list[min(i, len(q_right_list) - 1)]
        q = ready.copy()
        q[g.SIDES["left"]] = ql[g.SIDES["left"]]
        q[g.SIDES["right"]] = qr[g.SIDES["right"]]
        if not checker.clear(q):
            raise g.Abort("bimanual trajectory caused arm-to-arm or tray collision")
        out.append(q)
    return out


def _plan_vertical_column(body, checker, cfg, ready, side, along, inward, start_pose, h_from, h_to, step=0.01):
    """Solve a vertical sequence of collision-free arm poses from `h_from` to `h_to`."""
    band = np.radians(cfg.fingers_up_deg)
    direction = 1.0 if h_to >= h_from else -1.0
    dist = abs(h_to - h_from)
    n_steps = max(1, int(np.ceil(dist / step)))
    heights = np.linspace(h_from, h_to, n_steps + 1)[1:]
    poses = []
    pose = start_pose.copy()
    for h in heights:
        target = press.tray_point(cfg, along, inward, float(h))
        pose_next, error, violation = body.solve(
            side, target, pose, fingers_up=band, bank=np.radians(8), posture=pose, iterations=60
        )
        if error > press.REACHED or violation > 0.02 or not checker.clear(pose_next):
            return None
        pose = pose_next
        poses.append(press.with_arm(ready, pose, side))
    return poses


def _plan_way_in(body, checker, cfg, ready, side, along, inward, pose, height):
    """Route from `ready` to `pose` at `(along, inward, height)` via vertical approach if possible."""
    col_up = _plan_vertical_column(body, checker, cfg, ready, side, along, inward, pose, height, cfg.sweep_approach)
    if col_up:
        above = checker.route(ready, col_up[-1])
        if above is not None:
            return above + col_up[-2::-1] + [press.with_arm(ready, pose, side)]
    return checker.route(ready, press.with_arm(ready, pose, side), slab=False)


def _plan_way_out(body, checker, cfg, ready, side, along, inward, pose, height):
    """Route from `pose` at `(along, inward, height)` back to `ready`."""
    way_in = _plan_way_in(body, checker, cfg, ready, side, along, inward, pose, height)
    if way_in is None:
        return None
    return way_in[-2::-1] + [ready]


def _recover_to_ready(player, ready, gain=None):
    """Safely return to the hover/ready pose after a guard stop or abort."""
    try:
        player.back_to(ready, label="primitive retreat", gain=gain)
    except g.Abort:
        player.target = player.robot.state()[0].copy()
        player.move([ready], label="primitive recover", gain=gain)


# ---------------------------------------------------------------------------
# Primitive 1: Counter-moving bimanual yaw couple
# ---------------------------------------------------------------------------
def couple_turn(player, hand, checker, cfg, layout, direction="cw", length=0.16, rng=None,
                x_abs=0.22, y_center=-0.46, height=0.062):
    """Counter-moving bimanual yaw couple on top of the deformable batt with active finger grip.

    For `direction="cw"`, the left hand sweeps forward (+y) while the right hand sweeps
    backward (-y), rotating a +yaw diagonal batt clockwise in place. For `"ccw"`, the
    directions reverse.
    """
    if direction not in ("cw", "ccw"):
        raise ValueError(f"direction must be 'cw' or 'ccw', got {direction!r}")
    rng = np.random.default_rng(0) if rng is None else rng

    half_len = 0.5 * float(length)
    if direction == "cw":
        left_y, left_heading = y_center - half_len, float(np.pi / 2)
        right_y, right_heading = y_center + half_len, float(-np.pi / 2)
    else:
        left_y, left_heading = y_center + half_len, float(-np.pi / 2)
        right_y, right_heading = y_center - half_len, float(np.pi / 2)

    saved_twist = cfg.sweep_twist_deg
    cfg.sweep_twist_deg = 0.0
    try:
        left = press.plan_sweep(
            hand, checker, cfg, layout, (-abs(x_abs), left_y, height, left_heading, length), rng, twist=0.0, on_top=True
        )
        right = press.plan_sweep(
            hand, checker, cfg, layout, (abs(x_abs), right_y, height, right_heading, length), rng, twist=0.0, on_top=True
        )
    finally:
        cfg.sweep_twist_deg = saved_twist

    ready = layout["ready"]
    n_along = min(len(left["along"]), len(right["along"]))
    enter = _combine_bimanual_paths(left["enter"], right["enter"], ready, checker)
    along_path = _combine_bimanual_paths(left["along"][:n_along], right["along"][:n_along], ready, checker) if n_along else []
    leave = _combine_bimanual_paths(left["leave"], right["leave"], ready, checker)

    soft = np.ones(17)
    soft[g.SIDES["left"]] = cfg.press_gain
    soft[g.SIDES["right"]] = cfg.press_gain

    touch_limit = max(cfg.force, 38.0)
    touches = [press.Touch(hand, cfg, s, touch_limit) for s in ("left", "right")]

    def touch_guard(q, q_des, kp):
        res = [t(q, q_des, kp) for t in touches]
        return max(r[0] for r in res), any(r[1] for r in res)

    waiting = player.target.copy()
    result = {
        "primitive": "couple_turn",
        "direction": direction,
        "side": "both",
        "covered_cm": 0.0,
        "stopped": None,
        "peak_push_n": 0.0,
    }

    # Open fingers wide before descending into firm batt contact
    _set_hand_fingers(player, "both", 0.05, thumb_pitch=0.0, thumb_yaw=0.10, hold_s=0.10, gain=soft)
    try:
        down_outcome = player.move(enter, label=f"couple_{direction}_down", speed=cfg.press_speed, gain=soft,
                                   guard=touch_guard, settle=0.20)
        if down_outcome == "guard":
            # Firm contact on top of the batt; close fingers and execute couple from here.
            result["contact_on_descent"] = True

        # Actively close all 6 Inspire motors to dig/grip into the soft batt
        _set_hand_fingers(player, "both", 1.20, thumb_pitch=0.45, hold_s=0.25, gain=soft)

        if along_path:
            zero_l, zero_r, peak = [], [], [0.0]
            per_hand_limit = max(cfg.push_force, 36.0)

            def couple_push_guard(q, q_des, kp):
                fl = -hand.push_force("left", q, (kp * (q_des - q))[g.SIDES["left"]], left["direction"])
                fr = -hand.push_force("right", q, (kp * (q_des - q))[g.SIDES["right"]], right["direction"])
                if len(zero_l) < 10:
                    zero_l.append(fl)
                    zero_r.append(fr)
                    return 0.0, False
                net_l = fl - float(np.median(zero_l))
                net_r = fr - float(np.median(zero_r))
                net = max(net_l, net_r)
                peak[0] = max(peak[0], net)
                return net, net > per_hand_limit

            start_l = hand.contact("left", player.robot.state()[0])[0]
            start_r = hand.contact("right", player.robot.state()[0])[0]
            outcome = player.move(along_path, label=f"couple_{direction}_turn", speed=cfg.press_speed, gain=soft,
                                  guard=couple_push_guard, settle=0.25)
            if outcome == "guard":
                result["stopped"] = "push force limit"
            q_now = player.robot.state()[0]
            dist_l = float(np.linalg.norm((hand.contact("left", q_now)[0] - start_l)[:2]))
            dist_r = float(np.linalg.norm((hand.contact("right", q_now)[0] - start_r)[:2]))
            result["covered_cm"] = round(100.0 * 0.5 * (dist_l + dist_r), 1)
            result["peak_push_n"] = round(peak[0], 1)

        # Open fingers to cleanly release the batt before lifting
        _set_hand_fingers(player, "both", 0.10, thumb_pitch=0.05, thumb_yaw=0.15, hold_s=0.15, gain=soft)

        if result["stopped"] or down_outcome == "guard":
            _recover_to_ready(player, waiting, gain=soft)
        else:
            player.move(leave, label=f"couple_{direction}_back", gain=soft)
    finally:
        _set_hand_fingers(player, "both", cfg.sim_fingers)
    return result


# ---------------------------------------------------------------------------
# Primitive 2: Under-edge cup/scoop + lift-and-slide
# ---------------------------------------------------------------------------
def scoop_lift_slide(player, hand, checker, cfg, layout, side="right", x=0.18, y=-0.60,
                     dx=-0.10, dy=0.07, lift=0.025, rng=None):
    """Approach low onto/beside an overhanging batt edge with wide-open fingers,
    actively pinch/grip the edge, lift `lift` m to unweight the batt off the mu=1.38 timber rail,
    slide `(dx, dy)` while gripping, set down gently, and open fingers to release.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    rng = np.random.default_rng(0) if rng is None else rng

    along, inward = _slab_xy_to_tray(x, y)
    d_along, d_inward = -float(dx), float(dy)
    ready = layout["ready"]
    band = np.radians(cfg.fingers_up_deg)
    twist = np.radians(cfg.sweep_twist_deg)

    # Low height beside/onto the overhanging edge (1.5-3.0 cm above rim).
    planned = None
    for h_low in (0.015, 0.020, 0.025, 0.030):
        h_high = h_low + float(lift)
        start_pt = press.tray_point(cfg, along, inward, h_low)
        cands = press.candidates(hand, checker, cfg, side, start_pt, ready, ready, rng, starts=32, twist=twist)
        for start_pose in cands[:6]:
            enter = _plan_way_in(hand, checker, cfg, ready, side, along, inward, start_pose, h_low)
            if enter is None:
                continue
            lift_path = _plan_vertical_column(hand, checker, cfg, ready, side, along, inward,
                                              start_pose, h_low, h_high, step=0.005)
            if not lift_path:
                continue

            # Slide horizontally at h_high in 1 cm steps
            slide_dist = float(np.hypot(d_along, d_inward))
            n_slide = max(1, int(np.ceil(slide_dist / 0.01)))
            slide_path = []
            pose = lift_path[-1].copy()
            covered_frac = 0.0
            for k in range(1, n_slide + 1):
                frac = k / n_slide
                pt = press.tray_point(cfg, along + frac * d_along, inward + frac * d_inward, h_high)
                pose_next, err, viol = hand.solve(
                    side, pt, pose, fingers_up=band, bank=np.radians(8), posture=pose, iterations=60
                )
                if err > press.REACHED or viol > 0.02 or not checker.clear(pose_next):
                    break
                pose = pose_next
                covered_frac = frac
                slide_path.append(press.with_arm(ready, pose, side))

            end_along = along + covered_frac * d_along
            end_inward = inward + covered_frac * d_inward

            # Gentle set-down back to h_low
            set_down = _plan_vertical_column(hand, checker, cfg, ready, side, end_along, end_inward,
                                             pose, h_high, h_low, step=0.005)
            end_pose = set_down[-1] if set_down else pose
            end_h = h_low if set_down else h_high

            # Leave: lift cleanly from end_pose back to ready
            leave = _plan_way_out(hand, checker, cfg, ready, side, end_along, end_inward, end_pose, end_h)
            if leave is None:
                # Fall back to retreating via the lift height
                leave = _plan_way_out(hand, checker, cfg, ready, side, end_along, end_inward, pose, h_high)
                if leave is not None and set_down:
                    leave = list(reversed(set_down[:-1])) + [pose] + leave
            if leave is None:
                continue

            if planned is None or covered_frac > planned["covered_frac"]:
                planned = {
                    "h_low": h_low,
                    "enter": enter,
                    "lift": lift_path,
                    "slide": slide_path,
                    "set_down": set_down or [],
                    "leave": leave,
                    "covered_frac": covered_frac,
                }
            if planned["covered_frac"] >= 0.99:
                break
        if planned is not None and planned["covered_frac"] >= 0.99:
            break

    if planned is None:
        raise g.Abort(f"scoop_lift_slide: {side} hand cannot plan scoop at ({x:+.2f}, {y:+.2f})")

    soft = np.ones(17)
    soft[g.SIDES[side]] = cfg.press_gain
    waiting = player.target.copy()
    result = {
        "primitive": "scoop_lift_slide",
        "side": side,
        "h_low_cm": round(100.0 * planned["h_low"], 2),
        "lift_cm": round(100.0 * lift, 2),
        "covered_cm": 0.0,
        "stopped": None,
    }

    # Open fingers wide before descending onto/beside the overhanging batt edge
    _set_hand_fingers(player, side, 0.05, thumb_pitch=0.0, thumb_yaw=0.10, hold_s=0.10, gain=soft)
    try:
        touch = press.Touch(hand, cfg, side, max(cfg.force, 36.0))
        outcome = player.move(planned["enter"], label="scoop_enter", speed=cfg.press_speed, gain=soft,
                              guard=touch, settle=0.20)
        if outcome == "guard":
            # Contacted the overhanging batt edge during descent — grip right here and proceed.
            result["contact_on_descent"] = True

        # Actively close fingers to pinch/grip the batt edge
        _set_hand_fingers(player, side, 1.25, thumb_pitch=0.50, hold_s=0.25, gain=soft)

        player.move(planned["lift"], label="scoop_lift", speed=cfg.press_speed, gain=soft)

        if planned["slide"]:
            yaw_rad = np.radians(cfg.yaw_deg)
            step_vec = np.array([d_inward, d_along], dtype=float)
            norm = float(np.linalg.norm(step_vec))
            if norm > 1e-9:
                step_vec /= norm
            direction_3d = np.array([
                np.cos(yaw_rad) * step_vec[0] - np.sin(yaw_rad) * step_vec[1],
                np.sin(yaw_rad) * step_vec[0] + np.cos(yaw_rad) * step_vec[1],
                0.0,
            ])
            zero, peak = [], [0.0]
            push_limit = max(cfg.push_force, 36.0)

            def slide_guard(q, q_des, kp):
                f = -hand.push_force(side, q, (kp * (q_des - q))[g.SIDES[side]], direction_3d)
                if len(zero) < 10:
                    zero.append(f)
                    return 0.0, False
                net = f - float(np.median(zero))
                peak[0] = max(peak[0], net)
                return net, net > push_limit

            start_pos = hand.contact(side, player.robot.state()[0])[0]
            slide_out = player.move(planned["slide"], label="scoop_slide", speed=cfg.press_speed, gain=soft,
                                    guard=slide_guard, settle=0.25)
            end_pos = hand.contact(side, player.robot.state()[0])[0]
            result["covered_cm"] = round(100.0 * float(np.linalg.norm((end_pos - start_pos)[:2])), 1)
            result["peak_push_n"] = round(peak[0], 1)
            if slide_out == "guard":
                result["stopped"] = "slide force limit"

        if not result["stopped"] and planned["set_down"]:
            down_touch = press.Touch(hand, cfg, side, max(cfg.force, 28.0))
            player.move(planned["set_down"], label="scoop_setdown", speed=cfg.press_speed, gain=soft,
                        guard=down_touch, settle=0.15)

        # Open fingers to release the batt before retreating
        _set_hand_fingers(player, side, 0.10, thumb_pitch=0.05, thumb_yaw=0.15, hold_s=0.15, gain=soft)

        if result["stopped"] or outcome == "guard":
            _recover_to_ready(player, waiting, gain=soft)
        else:
            player.move(planned["leave"], label="scoop_leave", gain=soft)
    finally:
        _set_hand_fingers(player, side, cfg.sim_fingers)
    return result


# ---------------------------------------------------------------------------
# Primitive 3: Quick vertical palm taps on top of the batt
# ---------------------------------------------------------------------------
def top_taps(player, hand, checker, cfg, layout, points=(0.15, -0.15), taps=2, tap_depth=0.04, rng=None,
             inward=0.14):
    """Quick vertical palm taps on top of the batt to settle and flatten it incrementally."""
    rng = np.random.default_rng(0) if rng is None else rng
    ready = layout["ready"]
    twist = np.radians(cfg.sweep_twist_deg)
    h_hover = min(cfg.sweep_approach, sp.DEPTH + 0.045)
    h_tap = max(0.02, sp.DEPTH - float(tap_depth))
    tap_speed = min(cfg.speed, 0.42)

    point_results = []
    for pt in points:
        along = float(pt)
        side = "left" if press.tray_point(cfg, along, inward, 0.0)[1] >= 0 else "right"
        hover_pt = press.tray_point(cfg, along, inward, h_hover)

        plan_pt = None
        for hover_pose in press.candidates(hand, checker, cfg, side, hover_pt, ready, ready, rng, starts=24, twist=twist)[:5]:
            to_hover = checker.route(ready, press.with_arm(ready, hover_pose, side))
            if to_hover is None:
                continue
            down_col = _plan_vertical_column(hand, checker, cfg, ready, side, along, inward,
                                             hover_pose, h_hover, h_tap, step=0.01)
            if not down_col:
                continue
            up_col = list(reversed(down_col[:-1])) + [press.with_arm(ready, hover_pose, side)]
            back = to_hover[-2::-1] + [ready]
            plan_pt = {"to_hover": to_hover, "down": down_col, "up": up_col, "back": back}
            break

        if plan_pt is None:
            point_results.append({"along": along, "side": side, "taps_done": 0, "status": "out of reach"})
            continue

        soft = np.ones(17)
        soft[g.SIDES[side]] = cfg.press_gain
        player.move(plan_pt["to_hover"], label=f"tap_hover_{along:+.2f}")
        hover_q = plan_pt["to_hover"][-1]

        taps_done = 0
        peaks = []
        for t_idx in range(int(taps)):
            touch = press.Touch(hand, cfg, side, max(cfg.force, 26.0))
            outcome = player.move(plan_pt["down"], label=f"tap_down_{along:+.2f}_{t_idx + 1}",
                                  speed=tap_speed, gain=soft, guard=touch, settle=0.06)
            peaks.append(round(touch.peak, 1))
            taps_done += 1
            if outcome == "guard":
                player.back_to(hover_q, label=f"tap_up_{along:+.2f}_{t_idx + 1}", gain=soft)
            else:
                player.move(plan_pt["up"], label=f"tap_up_{along:+.2f}_{t_idx + 1}", speed=tap_speed, gain=soft)

        player.move(plan_pt["back"], label=f"tap_back_{along:+.2f}")
        point_results.append({
            "along": along,
            "side": side,
            "taps_done": taps_done,
            "peak_forces_n": peaks,
            "status": "ok",
        })

    return {"primitive": "top_taps", "points": point_results}


# ---------------------------------------------------------------------------
# Primitive 4: Broad-palm/forearm flattening press pass
# ---------------------------------------------------------------------------
def flatten_press(player, wrist, cfg, layout, force=35.0):
    """Broad-palm/forearm flattening press pass (`press.run_pass` starting from hover)."""
    press_layout = {**layout, "transit": [layout["transit"][-1]]}
    results = press.run_pass(player, wrist, cfg, press_layout, pause=lambda _: None,
                             limit=float(force), hold=cfg.hold)
    return {"primitive": "flatten_press", "force_limit_n": float(force), "segments": results}


# ---------------------------------------------------------------------------
# Primitive 5: Two-hand squaring push against the far wall (breaks diagonal wedging)
# ---------------------------------------------------------------------------
def square_push(player, hand, checker, cfg, layout, across_m=-0.03, length=0.12, x_abs=0.25,
                height=0.035, rng=None):
    """Two-hand symmetric push of the batt's near face against the far wall to square and seat it."""
    rng = np.random.default_rng(0) if rng is None else rng
    near_y = sp.TARGET[1] + float(np.clip(across_m, -0.08, 0.02)) - sp.SLAB[1] - 0.04
    y0 = float(np.clip(near_y, -0.78, -0.58))
    heading = float(np.pi / 2)
    push_len = float(np.clip(length, 0.05, 0.14))

    saved_twist = cfg.sweep_twist_deg
    cfg.sweep_twist_deg = 0.0
    try:
        left = press.plan_sweep(
            hand, checker, cfg, layout, (-abs(x_abs), y0, height, heading, push_len), rng, twist=0.0, on_top=False
        )
        right = press.plan_sweep(
            hand, checker, cfg, layout, (abs(x_abs), y0, height, heading, push_len), rng, twist=0.0, on_top=False
        )
    finally:
        cfg.sweep_twist_deg = saved_twist

    ready = layout["ready"]
    n_along = min(len(left["along"]), len(right["along"]))
    enter = _combine_bimanual_paths(left["enter"], right["enter"], ready, checker)
    along_path = _combine_bimanual_paths(left["along"][:n_along], right["along"][:n_along], ready, checker) if n_along else []
    leave = _combine_bimanual_paths(left["leave"], right["leave"], ready, checker)

    soft = np.ones(17)
    soft[g.SIDES["left"]] = cfg.press_gain
    soft[g.SIDES["right"]] = cfg.press_gain
    waiting = player.target.copy()
    result = {"primitive": "square_push", "side": "both", "covered_cm": 0.0, "stopped": None}

    try:
        # Curl fingers into a sturdy pushing posture right behind the near vertical face
        _set_hand_fingers(player, "both", 0.85, thumb_pitch=0.35, hold_s=0.15, gain=soft)
        down_out = player.move(enter, label="square_push_down", speed=cfg.press_speed, gain=soft, settle=0.2)
        if down_out != "guard" and along_path:
            start_l = hand.contact("left", player.robot.state()[0])[0]
            start_r = hand.contact("right", player.robot.state()[0])[0]
            out = player.move(along_path, label="square_push_in", speed=cfg.press_speed, gain=soft, settle=0.25)
            if out == "guard":
                result["stopped"] = "push force limit"
            q_now = player.robot.state()[0]
            dl = float(np.linalg.norm((hand.contact("left", q_now)[0] - start_l)[:2]))
            dr = float(np.linalg.norm((hand.contact("right", q_now)[0] - start_r)[:2]))
            result["covered_cm"] = round(100.0 * 0.5 * (dl + dr), 1)
        _set_hand_fingers(player, "both", 0.15, thumb_pitch=0.05, hold_s=0.10, gain=soft)
        if result["stopped"] or down_out == "guard":
            _recover_to_ready(player, waiting, gain=soft)
        else:
            player.move(leave, label="square_push_back", gain=soft)
    finally:
        _set_hand_fingers(player, "both", cfg.sim_fingers)
    return result


# ---------------------------------------------------------------------------
# Human-style continuous 3-phase bimanual choreography (mirrors booth_24 / booth_30)
# ---------------------------------------------------------------------------
def _solve_bimanual_point(hand, checker, cfg, seed_q, left_ai_h, right_ai_h, rng=None,
                          waist_fixed=True):
    """Solve collision-free bimanual 17-DOF pose for left/right `(along, inward, height)` targets."""
    rng = np.random.default_rng(0) if rng is None else rng
    band = np.radians(cfg.fingers_up_deg)
    bank = np.radians(8)
    targets = {
        "left": press.tray_point(cfg, *left_ai_h),
        "right": press.tray_point(cfg, *right_ai_h),
    }

    q = np.array(seed_q, float)
    solved_arms = {}
    for side in ("left", "right"):
        pose, err, viol = hand.solve(
            side, targets[side], q, fingers_up=band, bank=bank,
            heading=(1.0, 0.0), posture=q, iterations=80,
        )
        if err <= press.REACHED and viol <= 0.025 and checker.clear(press.with_arm(q, pose, side)):
            solved_arms[side] = pose[g.SIDES[side]]
            continue
        # Fallback: multi-start candidates near current seed
        cands = press.candidates(hand, checker, cfg, side, targets[side], q, q, rng, starts=20, twist=0.0)
        if not cands:
            return None
        solved_arms[side] = cands[0][g.SIDES[side]]

    out = q.copy()
    if waist_fixed:
        out[:3] = seed_q[:3]
    out[g.SIDES["left"]] = solved_arms["left"]
    out[g.SIDES["right"]] = solved_arms["right"]
    if not checker.clear(out):
        return None
    return out


def _plan_bimanual_cartesian(hand, checker, cfg, q_start, left_from, left_to, right_from, right_to,
                             step=0.015, rng=None, stop_on_fail=False):
    """Plan a continuous warm-started bimanual Cartesian line segment in `(along, inward, height)`."""
    l0, l1 = np.asarray(left_from, float), np.asarray(left_to, float)
    r0, r1 = np.asarray(right_from, float), np.asarray(right_to, float)
    dist = max(float(np.linalg.norm(l1 - l0)), float(np.linalg.norm(r1 - r0)))
    n_steps = max(1, int(np.ceil(dist / step)))
    path = []
    q = np.array(q_start, float)
    for k in range(1, n_steps + 1):
        t = k / n_steps
        lt = l0 + t * (l1 - l0)
        rt = r0 + t * (r1 - r0)
        q_next = _solve_bimanual_point(hand, checker, cfg, q, lt, rt, rng=rng)
        if q_next is None:
            if stop_on_fail:
                break
            return None
        path.append(q_next)
        q = q_next
    return path


def _near_edge_inward(tray_along, pose):
    """Estimate the batt's near-edge `inward` coordinate (m from near inner wall) at `tray_along`."""
    along_m, across_m, yaw_rad = float(pose[0]), float(pose[1]), float(pose[2])
    half_w = press.TRAY["inner_width"] / 2.0
    # Batt center in (tray_along, inward): tray_along = -slab_policy_x = -along_m
    batt_tray_along = -along_m
    batt_inward = half_w + across_m
    # Batt long axis rotated by +yaw_rad shifts +tray_along toward -inward
    s = float(tray_along) - batt_tray_along
    inward_centerline = batt_inward - s * float(np.sin(yaw_rad))
    return inward_centerline - half_w * float(np.cos(yaw_rad))


def human_place_sequence(player, hand, checker, cfg, layout, start_pose, rng=None,
                         read_pose_fn=None, on_snapshot=None):
    """Execute Derck's continuous 3-phase bimanual placement choreography (mirrors booth_24 / booth_30).

    Unlike the discrete primitive showcase, both hands stay together and stay LOW (+4–5 cm clearance)
    between phases with ZERO full retract to `ready` until ONE single clean lift at the very end:
      Phase 1 -- Full-edge wrap grip + bimanual pull/push/turn: approach the overhanging near edge
                 at low height with wide-open fingers (0.05) to wrap around the slab's depth,
                 clamp (1.15), square yaw and push/pull the batt cleanly over the cavity, release.
      Phase 2 -- Low-clearance continuous double-hand quick pats + square nudge: lift only ~4.5 cm,
                 perform 2 quick synchronized bimanual pats + inward square nudge into the far wall.
      Phase 3 -- Wide bimanual center-to-outward spread-flatten: glide low to center (x = +-0.14 m),
                 press both open palms down and sweep smoothly outward (+-0.14 -> +-0.34 m) while
                 pressing down, then perform ONE clean lift back to `ready`.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    ready = layout["ready"].copy()
    soft = np.ones(17)
    soft[g.SIDES["left"]] = cfg.press_gain
    soft[g.SIDES["right"]] = cfg.press_gain

    aborts = 0
    phases = {}

    def _snap(tag):
        if on_snapshot is not None:
            on_snapshot(tag)

    def _cur_pose():
        return read_pose_fn() if read_pose_fn is not None else start_pose

    def _make_touch_guard(limit_n):
        touches = [press.Touch(hand, cfg, s, float(limit_n)) for s in ("left", "right")]

        def _guard(q, q_des, kp):
            res = [t(q, q_des, kp) for t in touches]
            return max(r[0] for r in res), any(r[1] for r in res)

        return _guard

    def _move_bimanual(q_cur, l_from, l_to, r_from, r_to, label, speed, gain=soft,
                       guard=None, settle=0.04, step=0.015, stop_on_fail=False):
        nonlocal aborts
        path = _plan_bimanual_cartesian(
            hand, checker, cfg, q_cur, l_from, l_to, r_from, r_to,
            step=step, rng=rng, stop_on_fail=stop_on_fail,
        )
        if not path:
            # Fallback: try direct joint-space route to target pose
            q_end = _solve_bimanual_point(hand, checker, cfg, q_cur, l_to, r_to, rng=rng)
            if q_end is not None:
                path = checker.route(q_cur, q_end, slab=False)
        if not path:
            aborts += 1
            return q_cur, "plan_failed"
        try:
            outcome = player.move(path, label=label, speed=speed, gain=gain, guard=guard, settle=settle)
            return path[-1].copy(), outcome
        except g.Abort:
            aborts += 1
            return player.robot.state()[0].copy(), "abort"

    # Compute current hand (along, inward, height) from ready pose
    q_cur = ready.copy()
    along_m, across_m, yaw_rad = [float(v) for v in _cur_pose()]

    # ------------------------------------------------------------------
    # PHASE 1: Full-edge wrap grip + bimanual pull/push/turn into cavity
    # ------------------------------------------------------------------
    # Approach the overhanging near edge at low height (h ~ 0.045 m) with wide-open fingers
    # so the hand wraps around the slab's depth (fingers against/under edge, palm/thumb over top).
    x_p1 = 0.24
    l_along_1, r_along_1 = +x_p1, -x_p1
    edge_l = _near_edge_inward(l_along_1, (along_m, across_m, yaw_rad))
    edge_r = _near_edge_inward(r_along_1, (along_m, across_m, yaw_rad))
    # Start slightly outside each side's near edge, clamped to comfortable reachable front zone
    inw_start_l = float(np.clip(edge_l - 0.025, -0.075, 0.04))
    inw_start_r = float(np.clip(edge_r - 0.025, -0.075, 0.04))
    h_entry = 0.145
    h_wrap = 0.045

    _set_hand_fingers(player, "both", 0.05, thumb_pitch=0.0, thumb_yaw=0.10, hold_s=0.08, gain=soft)

    # Single initial move from ready to just above the near edge
    l_above = (l_along_1, inw_start_l, h_entry)
    r_above = (r_along_1, inw_start_r, h_entry)
    q_above = _solve_bimanual_point(hand, checker, cfg, ready, l_above, r_above, rng=rng)
    if q_above is not None:
        to_above = checker.route(ready, q_above, slab=False) or [q_above]
        player.move(to_above, label="p1_approach_edge", speed=cfg.speed, gain=soft, settle=0.04)
        q_cur = to_above[-1].copy()

    # Descend straight down around the overhanging near edge with wide-open fingers
    l_wrap = (l_along_1, inw_start_l, h_wrap)
    r_wrap = (r_along_1, inw_start_r, h_wrap)
    q_cur, out_down = _move_bimanual(
        q_cur, l_above, l_wrap, r_above, r_wrap,
        label="p1_wrap_down", speed=cfg.press_speed * 1.15, gain=soft,
        guard=_make_touch_guard(42.0), settle=0.06,
    )

    # Slide 3.5 cm onto/around the edge depth so fingers + palm cradle the batt edge
    inw_grip_l = float(np.clip(inw_start_l + 0.035, -0.05, 0.08))
    inw_grip_r = float(np.clip(inw_start_r + 0.035, -0.05, 0.08))
    l_grip = (l_along_1, inw_grip_l, h_wrap)
    r_grip = (r_along_1, inw_grip_r, h_wrap)
    q_cur, _ = _move_bimanual(
        q_cur, l_wrap, l_grip, r_wrap, r_grip,
        label="p1_wrap_engage", speed=cfg.press_speed, gain=soft, settle=0.05,
    )
    _snap("p1_wrap_grip")

    # Actively clamp all 6 Inspire motors around the edge depth
    _set_hand_fingers(player, "both", 1.15, thumb_pitch=0.45, thumb_yaw=0.80, hold_s=0.18, gain=soft)

    # Pull/push/turn BOTH hands together to a squared target line inside the cavity
    # Both hands finish at the same inward target -> naturally zeroes yaw AND pushes overhang in!
    inw_sq_target = float(np.clip(max(inw_grip_l, inw_grip_r) + 0.075, 0.06, 0.145))
    along_shift = float(np.clip(along_m * 0.70, -0.06, 0.06))
    l_sq = (float(np.clip(l_along_1 + along_shift, 0.14, 0.34)), inw_sq_target, h_wrap + 0.008)
    r_sq = (float(np.clip(r_along_1 + along_shift, -0.34, -0.14)), inw_sq_target, h_wrap + 0.008)
    q_cur, out_p1 = _move_bimanual(
        q_cur, l_grip, l_sq, r_grip, r_sq,
        label="p1_square_pull_in", speed=cfg.press_speed, gain=soft, settle=0.12, stop_on_fail=True,
    )
    _snap("p1_after_turn")

    # Release clamp and lift ONLY +4.5 cm (NO full retract to ready!)
    _set_hand_fingers(player, "both", 0.20, thumb_pitch=0.08, thumb_yaw=0.18, hold_s=0.08, gain=soft)
    h_low1 = l_sq[2] + 0.048
    l_lift1 = (l_sq[0], l_sq[1], h_low1)
    r_lift1 = (r_sq[0], r_sq[1], h_low1)
    q_cur, _ = _move_bimanual(
        q_cur, l_sq, l_lift1, r_sq, r_lift1,
        label="p1_low_lift", speed=cfg.speed * 0.85, gain=soft, settle=0.03,
    )
    phases["phase1_wrap_square"] = {"outcome": out_p1, "pose": [round(v, 4) for v in _cur_pose()]}

    # ------------------------------------------------------------------
    # PHASE 2: Low-clearance continuous double-hand quick pats + square nudge
    # ------------------------------------------------------------------
    # Stay LOW (~4.5 cm above batt) and glide smoothly to symmetric pat positions
    x_p2 = 0.20
    inw_p2 = 0.11
    h_pat_hover = 0.095
    h_pat_down1 = 0.030
    h_pat_down2 = 0.015
    tap_speed = min(cfg.speed, 0.44)

    _set_hand_fingers(player, "both", 0.25, thumb_pitch=0.10, thumb_yaw=0.20)
    l_p2_hov = (+x_p2, inw_p2, h_pat_hover)
    r_p2_hov = (-x_p2, inw_p2, h_pat_hover)
    q_cur, _ = _move_bimanual(
        q_cur, l_lift1, l_p2_hov, r_lift1, r_p2_hov,
        label="p2_glide_pat", speed=cfg.speed * 0.85, gain=soft, settle=0.02,
    )

    # Quick synchronized Pat 1 (down -> low +4.5 cm lift)
    l_pat1 = (+x_p2, inw_p2, h_pat_down1)
    r_pat1 = (-x_p2, inw_p2, h_pat_down1)
    q_cur, _ = _move_bimanual(
        q_cur, l_p2_hov, l_pat1, r_p2_hov, r_pat1,
        label="p2_pat1_down", speed=tap_speed, gain=soft,
        guard=_make_touch_guard(36.0), settle=0.04,
    )
    _snap("p2_pat1")

    h_pat_hover2 = 0.075
    l_p2_hov2 = (+x_p2, inw_p2 + 0.01, h_pat_hover2)
    r_p2_hov2 = (-x_p2, inw_p2 + 0.01, h_pat_hover2)
    q_cur, _ = _move_bimanual(
        q_cur, l_pat1, l_p2_hov2, r_pat1, r_p2_hov2,
        label="p2_pat1_up", speed=tap_speed, gain=soft, settle=0.02,
    )

    # Quick synchronized Pat 2 + continuous inward square nudge into the far wall
    l_pat2 = (+x_p2, inw_p2 + 0.01, h_pat_down2)
    r_pat2 = (-x_p2, inw_p2 + 0.01, h_pat_down2)
    q_cur, _ = _move_bimanual(
        q_cur, l_p2_hov2, l_pat2, r_p2_hov2, r_pat2,
        label="p2_pat2_down", speed=tap_speed, gain=soft,
        guard=_make_touch_guard(38.0), settle=0.04,
    )

    l_nudge = (+x_p2, inw_p2 + 0.055, h_pat_down2)
    r_nudge = (-x_p2, inw_p2 + 0.055, h_pat_down2)
    q_cur, out_nudge = _move_bimanual(
        q_cur, l_pat2, l_nudge, r_pat2, r_nudge,
        label="p2_square_nudge", speed=cfg.press_speed * 1.1, gain=soft, settle=0.06, stop_on_fail=True,
    )
    _snap("p2_pat2_nudge")

    # Lift ONLY +4.5 cm above batt to glide into Phase 3
    h_low2 = 0.065
    l_lift2 = (l_nudge[0], l_nudge[1], h_low2)
    r_lift2 = (r_nudge[0], r_nudge[1], h_low2)
    q_cur, _ = _move_bimanual(
        q_cur, l_nudge, l_lift2, r_nudge, r_lift2,
        label="p2_low_lift", speed=cfg.speed * 0.85, gain=soft, settle=0.02,
    )
    phases["phase2_low_pats_nudge"] = {"outcome": out_nudge, "pose": [round(v, 4) for v in _cur_pose()]}

    # ------------------------------------------------------------------
    # PHASE 3: Wide bimanual center-to-outward spread-flatten (+-0.14 -> +-0.34 m)
    # ------------------------------------------------------------------
    # Open palms flat and glide low to near-center (+-0.14 m)
    _set_hand_fingers(player, "both", 0.15, thumb_pitch=0.05, thumb_yaw=0.15)
    x_spread_in, x_spread_out = 0.14, 0.34
    inw_spread = 0.115
    h_spread_start = 0.012
    h_spread_end = -0.008

    l_c_hov = (+x_spread_in, inw_spread, h_low2)
    r_c_hov = (-x_spread_in, inw_spread, h_low2)
    q_cur, _ = _move_bimanual(
        q_cur, l_lift2, l_c_hov, r_lift2, r_c_hov,
        label="p3_glide_center", speed=cfg.speed * 0.85, gain=soft, settle=0.02,
    )

    # Press both flat palms smoothly down at center
    l_c_down = (+x_spread_in, inw_spread, h_spread_start)
    r_c_down = (-x_spread_in, inw_spread, h_spread_start)
    q_cur, _ = _move_bimanual(
        q_cur, l_c_hov, l_c_down, r_c_hov, r_c_down,
        label="p3_center_press", speed=cfg.press_speed * 1.1, gain=soft,
        guard=_make_touch_guard(42.0), settle=0.05,
    )
    _snap("p3_spread_start")

    # Smooth outward spread-flatten (+-0.14 -> +-0.37 m) while pressing down!
    l_w_end = (+x_spread_out, inw_spread - 0.015, h_spread_end)
    r_w_end = (-x_spread_out, inw_spread - 0.015, h_spread_end)
    q_cur, out_spread = _move_bimanual(
        q_cur, l_c_down, l_w_end, r_c_down, r_w_end,
        label="p3_spread_out", speed=cfg.press_speed * 1.15, gain=soft,
        settle=0.20, step=0.012, stop_on_fail=True,
    )
    _snap("p3_spread_wide")

    # ONE single clean lift back to `ready` at the very end!
    # Lift from the actual reached wide-spread pose to avoid any jump if stop_on_fail stopped early
    l_pos_end = hand.contact("left", q_cur)[0]
    r_pos_end = hand.contact("right", q_cur)[0]
    l_end_cur = (
        float(l_pos_end[1] - cfg.shift),
        float(l_pos_end[0] - cfg.standoff - press.TRAY["rim_width"]),
        float(l_pos_end[2] - cfg.rim_height - cfg.height_offset),
    )
    r_end_cur = (
        float(r_pos_end[1] - cfg.shift),
        float(r_pos_end[0] - cfg.standoff - press.TRAY["rim_width"]),
        float(r_pos_end[2] - cfg.rim_height - cfg.height_offset),
    )
    l_end_up = (l_end_cur[0], l_end_cur[1], 0.145)
    r_end_up = (r_end_cur[0], r_end_cur[1], 0.145)
    q_cur, _ = _move_bimanual(
        q_cur, l_end_cur, l_end_up, r_end_cur, r_end_up,
        label="p3_final_lift", speed=cfg.speed * 0.85, gain=soft, settle=0.03,
    )
    back_to_ready = checker.route(q_cur, ready, slab=False)
    if back_to_ready:
        player.move(back_to_ready, label="p3_back_ready", speed=cfg.speed, gain=soft)
    else:
        _recover_to_ready(player, ready, gain=soft)

    _set_hand_fingers(player, "both", cfg.sim_fingers)
    phases["phase3_spread_flatten"] = {"outcome": out_spread, "pose": [round(v, 4) for v in _cur_pose()]}
    return {"aborts": aborts, "phases": phases}


def bimanual_pull_back(player, hand, checker, cfg, layout, across_m=0.06, length=0.16, rng=None):
    """Two-hand simultaneous top-friction drag toward the robot (P2_pull & flat bridge)."""
    rng = np.random.default_rng(0) if rng is None else rng
    # Clamp start y inside G1's reachable top-of-batt zone; pull straight toward robot (-pi/2).
    y_candidates = [
        float(np.clip(-0.36 + 0.35 * min(across_m, 0.25), -0.44, -0.28)),
        -0.40,
        -0.46,
    ]
    h_drag = max(0.02, sp.DEPTH - 0.015)
    planned = None
    for y0 in y_candidates:
        for drag_len in (float(length), 0.12, 0.09):
            try:
                planned = press.plan_bimanual_sweep(
                    hand, checker, cfg, layout,
                    (0.18, y0, h_drag, -float(np.pi / 2), drag_len), rng,
                )
                break
            except g.Abort:
                continue
        if planned is not None:
            break
    if planned is None:
        # Fallback to single-hand scoop_lift_slide if far bridge is past bimanual reach.
        return scoop_lift_slide(player, hand, checker, cfg, layout, side="right",
                                x=0.18, y=-0.56, dx=0.0, dy=-0.08, lift=0.02, rng=rng)
    res = press.run_sweep(player, hand, cfg, planned)
    return {"primitive": "bimanual_pull_back", **res}


def forearm_roll_press(player, hand, checker, cfg, layout, side="both", inward=0.08,
                       roll_rad=0.90, direction=1.0, rng=None):
    """Lay the forearm / back-of-hand onto the slab and roll `wrist_roll` like a rolling pin.

    Zero finger/thumb load; uses G1's `left_wrist_roll` (idx 7) / `right_wrist_roll` (idx 14)
    to roll smoothly across the wool, breaking static friction while flattening and nudging it
    into the cavity. `direction=+1.0` rolls inward (toward far wall), `-1.0` rolls toward robot.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    ready = layout["ready"]
    twist = np.radians(cfg.sweep_twist_deg)
    h_hover = min(cfg.sweep_approach, sp.DEPTH + 0.045)
    h_contact = max(0.02, sp.DEPTH - 0.035)
    sides = ("left", "right") if side == "both" else (side,)
    wrist_roll_idx = {"left": 7, "right": 14}
    results = []

    for s in sides:
        along = 0.22 if s == "left" else -0.22
        hover_pt = press.tray_point(cfg, along, inward, h_hover)
        plan_pt = None
        for hover_pose in press.candidates(hand, checker, cfg, s, hover_pt, ready, ready, rng, starts=24, twist=twist)[:5]:
            to_hover = checker.route(ready, press.with_arm(ready, hover_pose, s))
            if to_hover is None:
                continue
            down_col = _plan_vertical_column(hand, checker, cfg, ready, s, along, inward,
                                             hover_pose, h_hover, h_contact, step=0.01)
            if not down_col:
                continue
            contact_q = down_col[-1].copy()
            # Build smooth 10-knot forearm wrist_roll sweep while holding contact on the wool.
            idx = wrist_roll_idx[s]
            base_roll = float(contact_q[idx])
            sign = float(direction) * (1.0 if s == "left" else -1.0)
            q_lo, q_hi = float(hand.low[idx]), float(hand.high[idx])
            roll_start = float(np.clip(base_roll - 0.5 * sign * roll_rad, q_lo + 0.05, q_hi - 0.05))
            roll_end = float(np.clip(base_roll + 0.5 * sign * roll_rad, q_lo + 0.05, q_hi - 0.05))
            roll_path = []
            for frac in np.linspace(0.0, 1.0, 10):
                q = contact_q.copy()
                q[idx] = roll_start + frac * (roll_end - roll_start)
                roll_path.append(q)
            up_col = list(reversed(down_col[:-1])) + [press.with_arm(ready, hover_pose, s)]
            back = to_hover[-2::-1] + [ready]
            plan_pt = {"to_hover": to_hover, "down": down_col, "roll": roll_path, "up": up_col, "back": back}
            break

        if plan_pt is None:
            results.append({"side": s, "status": "out of reach"})
            continue

        soft = np.ones(17)
        soft[g.SIDES[s]] = cfg.press_gain
        player.move(plan_pt["to_hover"], label=f"roll_hover_{s}")
        touch = press.Touch(hand, cfg, s, max(cfg.force, 25.0))
        player.move(plan_pt["down"], label=f"roll_down_{s}", speed=min(cfg.speed, 0.35), gain=soft, guard=touch, settle=0.05)
        player.move(plan_pt["roll"], label=f"roll_wrist_{s}", speed=min(cfg.speed, 0.30), gain=soft, settle=0.10)
        player.move(plan_pt["up"], label=f"roll_up_{s}", speed=min(cfg.speed, 0.40), gain=soft)
        player.move(plan_pt["back"], label=f"roll_back_{s}")
        results.append({"side": s, "status": "ok", "peak_force_n": round(touch.peak, 1)})

    return {"primitive": "forearm_roll_press", "sides": results}


def execute_primitive(name, player, hand, checker, cfg, layout, pose, rng=None):
    """Dispatch a router-selected physical motion primitive by name."""
    along, across, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    if name == "couple_turn_cw":
        for clen in (0.12, 0.09, 0.06):
            try:
                return couple_turn(player, hand, checker, cfg, layout, direction="cw", length=clen, rng=rng)
            except g.Abort:
                if clen == 0.06:
                    raise
    if name == "couple_turn_ccw":
        for clen in (0.12, 0.09, 0.06):
            try:
                return couple_turn(player, hand, checker, cfg, layout, direction="ccw", length=clen, rng=rng)
            except g.Abort:
                if clen == 0.06:
                    raise
    if name == "square_push":
        return square_push(player, hand, checker, cfg, layout, across_m=across, length=0.10, rng=rng)
    if name == "bimanual_pull_back":
        return bimanual_pull_back(player, hand, checker, cfg, layout, across_m=across, length=0.16, rng=rng)
    if name == "forearm_roll_press":
        direction = -1.0 if across > 0.01 else 1.0
        return forearm_roll_press(player, hand, checker, cfg, layout, side="both", inward=0.08,
                                  roll_rad=0.90, direction=direction, rng=rng)
    if name == "scoop_lift_slide":
        # Pick the overhanging side from the slab's current along offset and slide toward cavity centre.
        side = "right" if along >= 0.0 else "left"
        x = 0.18 if side == "right" else -0.18
        dx = float(np.clip(-along, -0.10, 0.10))
        if abs(dx) < 0.04:
            dx = -0.08 if side == "right" else 0.08
        dy = float(np.clip(-across, -0.07, 0.07))
        if abs(dy) < 0.03:
            dy = 0.07
        return scoop_lift_slide(player, hand, checker, cfg, layout, side=side,
                                x=x, y=-0.60, dx=dx, dy=dy, lift=0.025, rng=rng)
    if name == "top_taps":
        return top_taps(player, hand, checker, cfg, layout, points=(0.15, -0.15), taps=2, tap_depth=0.04, rng=rng)
    raise ValueError(f"Unknown motion primitive: {name!r}")


# ---------------------------------------------------------------------------
# Synthetic Reference-Motion Generator (compatible with tools/reference_motion.py)
# ---------------------------------------------------------------------------
def _encode_front_action(x, y, dx, dy, bimanual=False):
    """Invert `slab_policy.sweep_from_action(..., stance='front')` into a 5-dim action in [-1, 1]."""
    sign = 1.0 if x >= 0.0 else -1.0
    a0 = sign * float(np.clip((abs(x) - sp.FRONT_NEAR) / (sp.FRONT_FAR - sp.FRONT_NEAR), 0.0, 1.0))
    nearest, farthest = sp.front_span(x)
    if nearest > farthest:
        a1 = 0.0
    else:
        a1 = float(np.clip(2.0 * (y + sp.HALF_BLOCK - nearest) / max(farthest - nearest, 1e-6) - 1.0, -1.0, 1.0))
    move = np.array([dx, dy], dtype=float)
    norm = float(np.linalg.norm(move))
    if norm > sp.SWEEP:
        move = move * (sp.SWEEP / norm)
    a2 = float(np.clip(move[0] / sp.SWEEP, -1.0, 1.0))
    a3 = float(np.clip(move[1] / sp.SWEEP, -1.0, 1.0))
    a4 = 1.0 if bimanual else -1.0
    return [round(a0, 4), round(a1, 4), round(a2, 4), round(a3, 4), a4]


def _make_step(along_cm, across_cm, yaw_deg, sweeps_left, action, primitive):
    return {
        "along_cm": round(float(along_cm), 3),
        "across_cm": round(float(across_cm), 3),
        "yaw_deg": round(float(yaw_deg), 3),
        "sweeps_left": round(float(sweeps_left), 4),
        "action": action,
        "primitive": primitive,
    }


def generate_synthetic_demos(out_path, num_episodes=48, seed=42):
    """Write synthetic primitive demonstration episodes in `tools/reference_motion.py` JSONL schema.

    Every JSONL line carries `"source": "synthetic_primitives_v1"` and `"primitive"` metadata so
    it can be cleanly filtered or replaced once real human demonstration videos are available.
    """
    rng = np.random.default_rng(seed)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    episodes = []
    ep_idx = 0

    # 1. Counter-moving yaw couple episodes (diagonal starts, CW and CCW)
    n_couple = max(8, num_episodes // 4)
    for _ in range(n_couple):
        sign = 1.0 if ep_idx % 2 == 0 else -1.0
        along = float(rng.uniform(-6.0, 6.0))
        across = float(rng.uniform(-9.0, -2.0))
        yaw = float(sign * rng.uniform(9.0, 20.0))
        steps = []
        n_steps = 4
        for s in range(n_steps):
            left_frac = max(0.0, 1.0 - s / 10.0)
            if abs(yaw) > 3.5:
                # Counter-moving couple encoded as bimanual push/pull with sign matching yaw correction
                dy = 0.14 if yaw > 0 else -0.14
                act = _encode_front_action(0.22, -0.46, 0.0, dy, bimanual=True)
                steps.append(_make_step(along, across, yaw, left_frac, act, "couple_turn"))
                yaw *= float(rng.uniform(0.32, 0.48))
                along *= float(rng.uniform(0.75, 0.90))
                across += float(rng.uniform(-0.4, 0.8))
            else:
                # Finish with a light bimanual settling tap/push
                act = _encode_front_action(0.18, -0.44, 0.0, 0.04, bimanual=True)
                steps.append(_make_step(along, across, yaw, left_frac, act, "top_taps"))
                along *= 0.6
                across = float(np.clip(across + 1.0, -3.5, 0.0))
                yaw *= 0.5
        episodes.append({
            "episode_id": f"synth_{ep_idx:03d}",
            "source": SYNTHETIC_SOURCE,
            "primitive": "couple_turn",
            "steps": steps,
        })
        ep_idx += 1

    # 2. Under-edge scoop + lift-and-slide episodes (overhanging near-edge starts)
    n_scoop = max(8, num_episodes // 4)
    for _ in range(n_scoop):
        along = float(rng.uniform(-10.0, 10.0))
        across = float(rng.uniform(-13.0, -5.5))
        yaw = float(rng.uniform(-6.0, 6.0))
        steps = []
        for s in range(4):
            left_frac = max(0.0, 1.0 - s / 10.0)
            side_sign = 1.0 if along >= 0 else -1.0
            start_x = side_sign * float(rng.uniform(0.16, 0.24))
            dx = float(np.clip(-along / 100.0 * 0.85, -0.12, 0.12))
            dy = float(np.clip((-1.2 - across) / 100.0 * 0.75, 0.03, 0.12))
            act = _encode_front_action(start_x, -0.60, dx, dy, bimanual=False)
            steps.append(_make_step(along, across, yaw, left_frac, act, "scoop_lift_slide"))
            along += dx * 100.0 * float(rng.uniform(0.65, 0.85))
            across += dy * 100.0 * float(rng.uniform(0.65, 0.85))
            yaw *= float(rng.uniform(0.65, 0.85))
        episodes.append({
            "episode_id": f"synth_{ep_idx:03d}",
            "source": SYNTHETIC_SOURCE,
            "primitive": "scoop_lift_slide",
            "steps": steps,
        })
        ep_idx += 1

    # 3. Top-taps settling episodes (small residual offsets near ready-to-press)
    n_taps = max(8, num_episodes // 4)
    for _ in range(n_taps):
        along = float(rng.uniform(-3.5, 3.5))
        across = float(rng.uniform(-5.0, -0.5))
        yaw = float(rng.uniform(-4.0, 4.0))
        steps = []
        for s in range(3):
            left_frac = max(0.0, 1.0 - s / 10.0)
            tap_x = 0.16 if s % 2 == 0 else -0.16
            dx = float(np.clip(-along / 100.0 * 0.5, -0.04, 0.04))
            dy = float(np.clip((-1.2 - across) / 100.0 * 0.5, -0.02, 0.04))
            act = _encode_front_action(tap_x, -0.45, dx, dy, bimanual=False)
            steps.append(_make_step(along, across, yaw, left_frac, act, "top_taps"))
            along *= float(rng.uniform(0.45, 0.65))
            across = float(np.clip(across + dy * 100.0 * 0.7, -3.5, 0.2))
            yaw *= float(rng.uniform(0.45, 0.65))
        episodes.append({
            "episode_id": f"synth_{ep_idx:03d}",
            "source": SYNTHETIC_SOURCE,
            "primitive": "top_taps",
            "steps": steps,
        })
        ep_idx += 1

    # 4. Full composite sequence episodes: couple_turn -> scoop_lift_slide -> top_taps -> flatten_press
    while ep_idx < num_episodes:
        sign = 1.0 if ep_idx % 2 == 0 else -1.0
        along = float(rng.uniform(-8.0, 8.0))
        across = float(rng.uniform(-11.0, -5.0))
        yaw = float(sign * rng.uniform(8.0, 18.0))
        steps = []

        # Step 1: couple_turn
        dy_turn = 0.14 if yaw > 0 else -0.14
        steps.append(_make_step(along, across, yaw, 1.0, _encode_front_action(0.22, -0.46, 0.0, dy_turn, bimanual=True), "couple_turn"))
        yaw *= float(rng.uniform(0.25, 0.42))
        along *= float(rng.uniform(0.80, 0.95))

        # Step 2: scoop_lift_slide
        side_sign = 1.0 if along >= 0 else -1.0
        dx_s = float(np.clip(-along / 100.0 * 0.9, -0.12, 0.12))
        dy_s = float(np.clip((-1.5 - across) / 100.0 * 0.85, 0.04, 0.12))
        steps.append(_make_step(along, across, yaw, 0.9, _encode_front_action(side_sign * 0.18, -0.60, dx_s, dy_s, bimanual=False), "scoop_lift_slide"))
        along += dx_s * 100.0 * float(rng.uniform(0.7, 0.9))
        across += dy_s * 100.0 * float(rng.uniform(0.7, 0.9))
        yaw *= float(rng.uniform(0.55, 0.75))

        # Step 3: top_taps
        dx_t = float(np.clip(-along / 100.0 * 0.6, -0.05, 0.05))
        dy_t = float(np.clip((-1.2 - across) / 100.0 * 0.6, -0.02, 0.05))
        steps.append(_make_step(along, across, yaw, 0.8, _encode_front_action(0.16, -0.45, dx_t, dy_t, bimanual=False), "top_taps"))
        along *= 0.45
        across = float(np.clip(across + dy_t * 100.0 * 0.7, -3.5, 0.2))
        yaw *= 0.45

        # Step 4: flatten_press (ready-to-press state)
        steps.append(_make_step(along, across, yaw, 0.7, _encode_front_action(0.20, -0.50, 0.0, 0.02, bimanual=True), "flatten_press"))

        episodes.append({
            "episode_id": f"synth_{ep_idx:03d}",
            "source": SYNTHETIC_SOURCE,
            "primitive": "composite_sequence",
            "steps": steps,
        })
        ep_idx += 1

    with out_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep) + "\n")
    return out_path, len(episodes), sum(len(e["steps"]) for e in episodes)


# ---------------------------------------------------------------------------
# Full-G1 Level B showcase CLI
# ---------------------------------------------------------------------------
def run_demo(model_dir=".build/palm-upload/inspire-hand-dfq",
             along_cm=4.0, across_cm=-6.0, yaw_deg=14.0,
             friction=SLAB_TRAY_FRICTION, record_out=None, spawn=False):
    """Run a full-G1 Level B showcase: couple_turn -> scoop_lift_slide -> square_push -> top_taps -> flatten_press."""
    cfg = press.parse([
        "sweep", "--model-dir", str(model_dir),
        "--face", "palm", "--fingers-up-deg", "-15", "5", "--sim-fingers", "0.35",
        "--overpress", "0.02", "--inward", "0.06",
    ])
    directory = g.model_directory(cfg.model_dir)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)

    plan_checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(wrist, plan_checker, cfg)
    if layout is None:
        raise RuntimeError("No clear transit layout for G1")

    recorder = None
    if record_out is not None or spawn:
        from viz import mjrr
        if record_out is not None:
            record_out = Path(record_out)
            record_out.parent.mkdir(parents=True, exist_ok=True)
        mjrr.start(application="singelarity_motion_primitives", out=None if spawn else record_out, spawn=spawn)
        recorder = mjrr.Recorder(fps=30).install()

    robot = g.SimRobot(directory, add_level_b_scene(cfg, friction=friction), viewer=False,
                       fingers=cfg.sim_fingers, face=cfg.face)
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    tray1_center = np.array([cfg.standoff + dims["outer_width"] / 2, cfg.shift])
    slab_id = robot.model.body("slab").id
    slab_q = robot.model.joint("slab_free").qposadr[0]

    yaw_world = np.pi / 2 + np.radians(yaw_deg)
    slab_xy = tray1_center + np.array([across_cm / 100.0, -along_cm / 100.0])
    robot.data.qpos[slab_q:slab_q + 7] = (
        *slab_xy,
        cfg.rim_height + dims["cavity_depth"] / 2 + 0.01,
        np.cos(yaw_world / 2), 0.0, 0.0, np.sin(yaw_world / 2),
    )
    mujoco.mj_forward(robot.model, robot.data)
    for _ in range(250):
        mujoco.mj_step(robot.model, robot.data)

    def read_pose():
        pos = robot.data.xpos[slab_id][:2] - tray1_center
        rot = robot.data.xmat[slab_id].reshape(3, 3)
        w_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        return float(-pos[1]), float(pos[0]), float(sp.wrap(w_yaw - np.pi / 2))

    def seated_height_cm():
        return (float(robot.data.xpos[slab_id][2]) - (cfg.rim_height - dims["cavity_depth"] / 2)) * 100.0

    def log_pose(tag):
        a, c, y_rad = read_pose()
        h = seated_height_cm()
        print(f"[{tag:18s}] along={a*100:+6.2f}cm  across={c*100:+6.2f}cm  yaw={np.degrees(y_rad):+6.2f}deg  z={h:+5.2f}cm",
              flush=True)
        return {"stage": tag, "along_cm": round(a * 100.0, 2), "across_cm": round(c * 100.0, 2),
                "yaw_deg": round(float(np.degrees(y_rad)), 2), "height_cm": round(h, 2)}

    player = g.Player(robot, wrist, speed=cfg.speed)
    rng = np.random.default_rng(0)
    progression = []

    progression.append(log_pose("start"))
    player.engage()
    try:
        player.move(layout["transit"], label="transit")

        # 1. Counter-moving bimanual yaw couple (active palm-down grip)
        turn_dir = "cw" if read_pose()[2] >= 0 else "ccw"
        res_turn = couple_turn(player, hand, plan_checker, cfg, layout, direction=turn_dir, length=0.16, rng=rng)
        print(f"  -> couple_turn({turn_dir}): covered={res_turn['covered_cm']}cm peak={res_turn['peak_push_n']}N stopped={res_turn['stopped']}", flush=True)
        progression.append(log_pose("after_couple_turn"))

        # 2. Under-edge cup/scoop + lift-and-slide (active pinch grip)
        res_scoop = scoop_lift_slide(player, hand, plan_checker, cfg, layout,
                                     side="right", x=0.18, y=-0.60, dx=-0.10, dy=0.07, lift=0.025, rng=rng)
        print(f"  -> scoop_lift_slide: h_low={res_scoop['h_low_cm']}cm covered={res_scoop['covered_cm']}cm stopped={res_scoop['stopped']}", flush=True)
        progression.append(log_pose("after_scoop"))

        # 3. Two-hand squaring push against the far wall
        res_sq = square_push(player, hand, plan_checker, cfg, layout, across_m=read_pose()[1], length=0.12, rng=rng)
        print(f"  -> square_push: covered={res_sq['covered_cm']}cm stopped={res_sq['stopped']}", flush=True)
        progression.append(log_pose("after_square_push"))

        # 4. Quick vertical palm taps on top
        res_taps = top_taps(player, hand, plan_checker, cfg, layout, points=(0.15, -0.15), taps=2, tap_depth=0.04, rng=rng)
        tap_summary = ", ".join(f"{p['along']:+.2f}:{p['taps_done']}x" for p in res_taps["points"])
        print(f"  -> top_taps: {tap_summary}", flush=True)
        progression.append(log_pose("after_top_taps"))

        # 5. Broad-palm/forearm flattening press pass
        res_press = flatten_press(player, wrist, cfg, layout, force=35.0)
        print(f"  -> flatten_press: {len(res_press['segments'])} segments pressed (limit=35N)", flush=True)
        progression.append(log_pose("after_flatten"))
    finally:
        player.release()
        if recorder is not None:
            recorder.finish()
            if record_out is not None:
                print(f"Recorded Level B motion-primitives demo -> {record_out}", flush=True)

    return progression


def _render_human_comparison(g1_frames, out_path, booth24_rrd=None):
    """Render a 6-frame side-by-side comparison JPEG: booth_24 human (top) vs G1 (bottom)."""
    import io
    from PIL import Image, ImageDraw

    if booth24_rrd is None:
        booth24_rrd = Path.home() / "gm461_recordings/2026-11-28_17-08-04_booth_24/recording.rrd"

    w, h = 440, 330
    n_cols = min(6, len(g1_frames))
    if n_cols == 0:
        return

    human_imgs = []
    if Path(booth24_rrd).exists():
        from tools.extract_human_demos import _extract_rgb_jpegs
        jpegs = _extract_rgb_jpegs(Path(booth24_rrd))
        # Key booth_24 moments mirroring the 6 G1 phases:
        # edge-wrap grab -> pull/turn square -> pat 1 -> pat 2 / nudge -> center press -> wide spread
        target_frames = [8, 15, 22, 27, 34, 44]
        for fi in target_frames[:n_cols]:
            idx = min(fi, len(jpegs) - 1)
            img = Image.open(io.BytesIO(jpegs[idx])).resize((w, h), Image.Resampling.LANCZOS)
            human_imgs.append((f"HUMAN booth_24 f{idx}", img))

    n_rows = 2 if human_imgs else 1
    canvas = Image.new("RGB", (w * n_cols, h * n_rows), (24, 28, 34))
    draw = ImageDraw.Draw(canvas)

    if human_imgs:
        for col, (label, img) in enumerate(human_imgs):
            canvas.paste(img, (col * w, 0))
            draw.rectangle([col * w, 0, col * w + 220, 22], fill=(0, 0, 0))
            draw.text((col * w + 6, 4), label, fill=(255, 220, 80))

    g1_row_y = h if human_imgs else 0
    for col, (label, rgb) in enumerate(g1_frames[:n_cols]):
        img = Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS)
        canvas.paste(img, (col * w, g1_row_y))
        draw.rectangle([col * w, g1_row_y, col * w + 310, g1_row_y + 22], fill=(0, 0, 0))
        draw.text((col * w + 6, g1_row_y + 4), label, fill=(100, 255, 160))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    print(f"Saved 6-frame human vs G1 comparison -> {out_path}", flush=True)


def run_human_demo(model_dir=".build/palm-upload/inspire-hand-dfq",
                   along_cm=4.0, across_cm=-6.0, yaw_deg=14.0,
                   friction=SLAB_TRAY_FRICTION, record_out=None, spawn=False,
                   preview_out=None):
    """Run Derck's continuous 3-phase bimanual choreography on the converged elliptic-cone `mix` slab."""
    cfg = press.parse([
        "sweep", "--model-dir", str(model_dir),
        "--face", "palm", "--fingers-up-deg", "-15", "5", "--sim-fingers", "0.25",
        "--overpress", "0.02", "--inward", "0.06",
    ])
    directory = g.model_directory(cfg.model_dir)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)

    plan_checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(wrist, plan_checker, cfg)
    if layout is None:
        raise RuntimeError("No clear transit layout for G1")

    recorder = None
    if record_out is not None or spawn:
        from viz import mjrr
        if record_out is not None:
            record_out = Path(record_out)
            record_out.parent.mkdir(parents=True, exist_ok=True)
        mjrr.start(application="singelarity_human_style", out=None if spawn else record_out, spawn=spawn)
        recorder = mjrr.Recorder(fps=30).install()

    robot = g.SimRobot(directory, add_level_b_scene(cfg, slab_model="mix", friction=friction),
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
    robot.data.qpos[slab_q:slab_q + 7] = (
        *slab_xy,
        cfg.rim_height + dims["cavity_depth"] / 2 + 0.01,
        np.cos(yaw_world / 2), 0.0, 0.0, np.sin(yaw_world / 2),
    )
    mujoco.mj_forward(robot.model, robot.data)
    for _ in range(250):
        mujoco.mj_step(robot.model, robot.data)

    def read_pose():
        pos = robot.data.xpos[slab_id][:2] - tray1_center
        rot = robot.data.xmat[slab_id].reshape(3, 3)
        w_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        return float(-pos[1]), float(pos[0]), float(sp.wrap(w_yaw - np.pi / 2))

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

    def log_pose(tag):
        a, c, y_rad = read_pose()
        h = seated_height_cm()
        me = max_edge_cm()
        print(
            f"[{tag:18s}] along={a*100:+6.2f}cm  across={c*100:+6.2f}cm  "
            f"yaw={np.degrees(y_rad):+6.2f}deg  z={h:+5.2f}cm  max_edge={me:+5.2f}cm",
            flush=True,
        )
        return {
            "stage": tag,
            "along_cm": round(a * 100.0, 2),
            "across_cm": round(c * 100.0, 2),
            "yaw_deg": round(float(np.degrees(y_rad)), 2),
            "height_cm": round(h, 2),
            "max_edge_cm": round(me, 2),
        }

    # Optional offscreen renderer for 6-frame visual comparison against booth_24
    renderer = None
    cam = None
    snapshots = []
    if preview_out is not None:
        renderer = mujoco.Renderer(robot.model, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [tray1_center[0] - 0.05, tray1_center[1] - 0.05, cfg.rim_height + 0.06]
        cam.distance = 1.65
        cam.azimuth = 148.0
        cam.elevation = -34.0

    def capture_snap(tag):
        if renderer is None:
            return
        a, c, y_rad = read_pose()
        me = max_edge_cm()
        renderer.update_scene(robot.data, camera=cam)
        rgb = renderer.render().copy()
        label = f"G1 {tag} | y={np.degrees(y_rad):+.1f}d edge={me:.1f}cm"
        snapshots.append((label, rgb))

    player = g.Player(robot, wrist, speed=cfg.speed)
    rng = np.random.default_rng(0)

    before = log_pose("start")
    player.engage()
    seq_res = {"aborts": 0, "phases": {}}
    try:
        player.move(layout["transit"], label="transit")
        seq_res = human_place_sequence(
            player, hand, plan_checker, cfg, layout, read_pose(),
            rng=rng, read_pose_fn=read_pose, on_snapshot=capture_snap,
        )
        after = log_pose("after_human_style")
        print(
            f"Human-style summary: aborts={seq_res['aborts']}  "
            f"before=({before['along_cm']:+.2f}, {before['across_cm']:+.2f})cm yaw={before['yaw_deg']:+.2f}deg "
            f"edge={before['max_edge_cm']:.2f}cm -> "
            f"after=({after['along_cm']:+.2f}, {after['across_cm']:+.2f})cm yaw={after['yaw_deg']:+.2f}deg "
            f"edge={after['max_edge_cm']:.2f}cm",
            flush=True,
        )
    finally:
        player.release()
        if renderer is not None:
            renderer.close()
        if recorder is not None:
            recorder.finish()
            if record_out is not None:
                print(f"Recorded human-style G1 demo -> {record_out}", flush=True)

    if preview_out is not None and snapshots:
        _render_human_comparison(snapshots, preview_out)

    return {"before": before, "after": after, "aborts": seq_res["aborts"], "phases": seq_res["phases"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="Run the 4-primitive Level B G1 showcase")
    parser.add_argument("--human-style", action="store_true",
                        help="Run Derck's continuous 3-phase bimanual choreography (mirrors booth_24/booth_30)")
    parser.add_argument("--preview-out", type=Path, default=None,
                        help="Optional 6-frame human-vs-G1 comparison JPEG output path (for --human-style)")
    parser.add_argument("--generate-demos", nargs="?", const="assets/reference_motions/synthetic_primitives.jsonl",
                        default=None, help="Generate synthetic reference-motion JSONL (default: assets/reference_motions/synthetic_primitives.jsonl)")
    parser.add_argument("--num-episodes", type=int, default=48, help="Number of synthetic episodes to generate")
    parser.add_argument("--model-dir", default=".build/palm-upload/inspire-hand-dfq")
    parser.add_argument("--along-cm", type=float, default=4.0)
    parser.add_argument("--across-cm", type=float, default=-6.0)
    parser.add_argument("--yaw-deg", type=float, default=14.0)
    parser.add_argument("--friction", type=float, default=SLAB_TRAY_FRICTION)
    parser.add_argument("--out", type=Path, default=REPO / "runs/rerun/synthetic-primitives-demo.rrd")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()

    if not args.demo and not args.human_style and args.generate_demos is None:
        parser.error("pass --demo, --human-style, and/or --generate-demos")

    if args.generate_demos is not None:
        target = Path(args.generate_demos)
        if not target.is_absolute():
            target = REPO / target
        path, n_eps, n_steps = generate_synthetic_demos(target, num_episodes=args.num_episodes)
        print(f"Generated {n_eps} synthetic episodes ({n_steps} steps, source={SYNTHETIC_SOURCE}) -> {path}", flush=True)

    if args.demo:
        run_demo(
            model_dir=args.model_dir,
            along_cm=args.along_cm,
            across_cm=args.across_cm,
            yaw_deg=args.yaw_deg,
            friction=args.friction,
            record_out=args.out,
            spawn=args.spawn,
        )
    if args.human_style:
        run_human_demo(
            model_dir=args.model_dir,
            along_cm=args.along_cm,
            across_cm=args.across_cm,
            yaw_deg=args.yaw_deg,
            friction=args.friction,
            record_out=args.out,
            spawn=args.spawn,
            preview_out=args.preview_out,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

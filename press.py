"""Press the near edge of an insulation slab into the tray with the G1's wrists.

The step this automates: the slab already has its far edge in the cavity and its near edge
resting on the near rail. The robot stands at the tray's outer long side and pushes the near
edge down at a few points along it. Each press stops when the force reaches a limit or the hand
is at seated height.

The underside of the wrist does the pressing, with the back of the hand down and the fingers
closed and level or tipped up. That is the sturdiest part of the arm, and it keeps the wrist
motors, thumb and fingers out of the load (--face palm turns the hand the other way up).

Every press is also a measurement. The tool notes the height at which the hand first met
resistance (where the slab was) and the height at which it stopped (where the slab is now), both
relative to the rim top. That gives a fill reading per point without any camera.

    python press.py preview                   plan, play it in MuJoCo, report
    python press.py preview --viewer          the same with a window (macOS: mjpython)
    python press.py state --robot enp3s0      read-only check of the connection to the robot
    python press.py ready --robot enp3s0      arms up over the tray and back, no contact
    python press.py touch 0.3 --robot enp3s0  hover a wrist over the near inner edge, TRAY EMPTY: shows
                                              where the tool thinks the tray is
    python press.py stance --robot enp3s0     the same with each wrist in turn, 30 cm either side, TRAY
                                              EMPTY: you type in how far off each is, it says how the
                                              robot stands and refuses a stance that is too far off
    python press.py calibrate --robot enp3s0  the press motions in free air, TRAY EMPTY: records what
                                              the force estimate reads without contact
    python press.py probe --robot enp3s0      light touches only: measure, do not seat
    python press.py pass  --robot enp3s0      the press pass
    python press.py sweep --x 0.1 --y -0.62 --heading-deg 90 --length 0.12 --robot enp3s0
                                              one sweep as slab_env.py describes it: wrist down beside or
                                              on the slab, then along a line (push or drag)

Without --robot every command runs in simulation. The tray pose is given relative to where the
robot stands (--standoff, --shift, --yaw-deg). Measure it with `touch` and keep one JSON file per
marked standing position (--config), so that nothing is edited at the robot but numbers.

Runs are saved under runs/ as an .npz of joint states and commands and a .json of settings and
results. The arms go out sideways first (a T-pose, like Unitree's arm example) because a forward
swing from hanging would hit the tray: keep 0.75 m free on both sides of the robot.
"""

import argparse
import copy
import itertools
import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np

import g1_arms as g

TRAY = {"outer_length": 1.31, "outer_width": 0.6175, "outer_depth": 0.128, "inner_length": 1.21,
        "inner_width": 0.5175, "cavity_depth": 0.116, "rim_width": 0.05, "backing_thickness": 0.012}
ARM_SIDE = np.array([0.0, 1.40, 0.0, 1.28, 0.0, 0.0, 0.0])    # left arm out sideways
ARM_BACK = np.array([0.5, 0.20, 0.0, 1.28, 0.0, 0.0, 0.0])    # hanging, swung back from the shoulder
ARM_BACK_SIDE = np.array([0.5, 1.40, 0.0, 1.28, 0.0, 0.0, 0.0])   # out sideways, still swung back
ARM_FOLD = np.array([0.0, 1.40, 0.0, 0.00, 0.0, 0.0, 0.0])    # forearm swung forward at shoulder height
ARM_FRONT = {"palm": np.array([-0.3, 0.25, 0.0, 0.3, 1.45, 0.0, 0.0]),    # hand in front, palm down
             "back": np.array([-0.3, 0.25, 0.0, 0.3, -1.45, 0.0, 0.0])}   # hand in front, palm up
FLIP = np.array([1, -1, -1, 1, -1, 1, -1], float)             # left arm angles to right arm angles
REACHED = 0.003                                               # metres: a pose counts as solved below this
BACK_OFF = 0.05                                               # metres a hand backs along its track after a push, before lifting


def both_arms(left):
    pose = g.PARK.copy()
    pose[g.SIDES["left"]], pose[g.SIDES["right"]] = left, FLIP * left
    return pose


def tray_point(cfg, along, inward, height):
    """A point given in tray terms, in the robot's frame (x forward, y left, z up from the floor).

    `along` runs along the near edge from the tray centre, positive to the robot's left; `inward`
    is measured from the near inner face into the cavity; `height` is above the rim top.
    """
    yaw = np.radians(cfg.yaw_deg)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    x, y = np.array([cfg.standoff, cfg.shift]) + rotation @ np.array([TRAY["rim_width"] + inward, along])
    return np.array([x, y, cfg.rim_height + height + cfg.height_offset])


STANCE_ALONG = 0.30                                           # where `stance` hovers the wrists, either side
STANCE_OK = (0.015, 1.5)                                      # metres and degrees a stance may be off


def stance_from_offsets(cfg, left, right, along=STANCE_ALONG):
    """Where the tray really is, from what `stance` showed: (standoff, yaw in degrees).

    The wrists were sent over the near inner edge at +along (left) and -along (right) as `cfg`
    places the tray. `left` and `right` are how far each was seen from the real edge, metres,
    positive further into the cavity. The answer is the standoff and yaw for which the two hover
    points lie that far inside; a shift along the tray cannot be seen this way and is kept.
    """
    points = [tray_point(cfg, sign * along, 0.0, 0.0)[:2] for sign in (1, -1)]

    def seen(standoff, yaw_deg):
        real = copy.copy(cfg)
        real.standoff, real.yaw_deg = standoff, yaw_deg
        out = []
        for sign, point in zip((1, -1), points):
            edge = tray_point(real, sign * along, 0.0, 0.0)[:2]
            inward = tray_point(real, sign * along, 1.0, 0.0)[:2] - edge
            out.append((point - edge) @ inward)
        return np.array(out)

    guess, wanted = np.array([cfg.standoff, cfg.yaw_deg], float), np.array([left, right], float)
    for _ in range(20):                                           # Newton steps on two numbers
        now = seen(*guess)
        slope = np.column_stack([(seen(*(guess + step)) - now) / 1e-4 for step in (np.array([1e-4, 0]), np.array([0, 1e-4]))])
        guess = guess + np.linalg.solve(slope, wanted - now)
    return float(guess[0]), float(guess[1])


class Checker:
    """Says whether a pose is clear: the robot against itself and the trays, without running physics.

    Anything closer than 8 mm counts as touching. Pairs that are that close even with the arms
    hanging are neighbours in the model and are ignored, as are the parts of one hand among
    themselves. The slab is ignored unless asked for, because pressing means touching it.
    """

    def __init__(self, scene, cfg):
        self.model = copy.deepcopy(scene.model)                  # its safety margin must not leak into the physics
        self.data = mujoco.MjData(self.model)
        self.qadr, self.hinge, self.angle = scene.qadr, scene.hinge, scene.data.qpos[scene.hinge]
        self.fingers = [self.model.joint(f"{p}_{finger}_{part}_joint").qposadr[0] for p in "LR"
                        for finger in ("index", "middle", "ring", "pinky") for part in ("proximal", "intermediate")]
        self.closed = cfg.sim_fingers
        self.margin = 0.008
        self.model.geom_margin[:] = self.margin
        if cfg.slab_on_top is not None:                           # the box where a slab on the rims may lie
            self.model.geom_conaffinity[self.model.geom("slab_zone").id] = 1
        self.neighbours = set()
        self.neighbours = self.touching(g.PARK)

    def touching(self, pose, slab=False):
        self.data.qpos[:] = 0
        self.data.qpos[self.qadr] = pose
        self.data.qpos[self.fingers] = self.closed
        self.data.qpos[self.hinge] = self.angle
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        pairs = set()
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            a, b = sorted(self.model.body(self.model.geom_bodyid[geom]).name for geom in (contact.geom1, contact.geom2))
            same_hand = a[:2] in ("L_", "R_") and a[:2] == b[:2]
            if contact.dist < self.margin and not same_hand and (slab or not {"slab", "slab_zone"} & {a, b}):
                pairs.add((a, b))
        return pairs - self.neighbours

    def clear(self, pose, slab=False):
        return not self.touching(pose, slab)

    def clear_line(self, start, end, slab=False):
        steps = max(2, int(np.ceil(np.abs(end - start).max() / 0.04)))
        return all(self.clear(start + (end - start) * t, slab) for t in np.linspace(0, 1, steps + 1))

    def route(self, start, end, slab=True):
        """Knots from `start` to `end` that stay clear of everything (the slab too, unless
        slab=False), or None.

        Tries the straight line in joint space, then moving the joints in groups one after the
        other, in every order: waist, then per joint for both arms together.
        """
        if self.clear_line(start, end, slab=slab):
            return [end]
        groups = [[0, 1, 2]] + [[3 + i, 10 + i] for i in range(4)] + [[7, 8, 9, 14, 15, 16]]
        for order in itertools.permutations(range(len(groups))):
            knots, pose = [], np.array(start, float)
            for index in order:
                step = pose.copy()
                step[groups[index]] = end[groups[index]]
                if np.abs(step - pose).max() < 1e-6:
                    continue
                if not self.clear_line(pose, step, slab=slab):
                    break
                knots.append(step)
                pose = step
            else:
                return knots
        return None


def candidates(body, checker, cfg, side, target, base, reference, rng, starts=16, twist=0.0):
    """Arm poses with the hand's pressing point at `target`, most comfortable first.

    The solver starts from the reference pose and from variations of it, so the answers stay in
    one natural family. Poses that reach the target and touch nothing are ranked: near the
    reference, away from joint limits, wrist above the hand so the forearm clears the rail.
    """
    arm = g.SIDES[side]
    band = np.radians(cfg.fingers_up_deg)
    found = []
    for attempt in range(starts + 1):
        seed = np.array(base, float)
        seed[arm] = reference[arm] + (0 if attempt == 0 else rng.normal(0, 0.5, 7))
        seed = body.clamp(seed)
        pose, error, violation = body.solve(side, target, seed, fingers_up=band, bank=np.radians(8), heading=(1.0, 0.0),
                                            waist_yaw=twist, posture=seed, iterations=120)
        if error > REACHED or violation > 0.02 or not checker.clear(pose):
            continue
        elbow, wrist, point = body.arm_points(side, pose)
        margin = np.minimum(pose - body.lower, body.upper - pose)[arm].min()
        score = (-np.abs(pose[arm] - reference[arm]).mean() + min(margin, 0.3) + 5 * min(wrist - point, 0.06))
        found.append((score, pose))
    return [pose for _, pose in sorted(found, key=lambda item: -item[0])]


def plan(body, checker, cfg):
    """Joint poses for the whole pass, every one checked to be clear of the robot and the trays."""
    rng = np.random.default_rng(0)                               # same plan every time
    base = both_arms(ARM_FRONT[cfg.face])
    base[2] = np.radians(cfg.lean_deg)
    band = np.radians(cfg.fingers_up_deg)

    def climb(side, along, pose, bottom):
        """Poses every centimetre from just above `bottom` up to the approach height, or None."""
        poses = []
        for height in np.arange(bottom + 0.01, cfg.approach + 1e-9, 0.01):
            pose, error, violation = body.solve(side, tray_point(cfg, along, cfg.inward, height), pose,
                                                fingers_up=band, bank=np.radians(8), posture=pose, iterations=60)
            if error > REACHED or violation > 0.02 or not checker.clear(pose):
                return None
            poses.append(pose)
        return poses

    def column(side, along, others, like):
        """(lowest pose, poses above it up to the approach height, lowest height), or None.

        Starts at the deepest height and moves up until some pose there can also be raised to the
        approach height in small steps. `others` holds the pose of the arm that is not moving.
        """
        for height in np.arange(-cfg.overpress, cfg.approach - 0.05, 0.01):
            target = tray_point(cfg, along, cfg.inward, height)
            for pose in candidates(body, checker, cfg, side, target, others, like, rng)[:5]:
                up = climb(side, along, pose, height)
                if up:
                    return pose, up, float(height)
        return None

    ready = base.copy()
    reference = base.copy()
    for side, sign in (("left", 1), ("right", -1)):              # where each arm waits; also the reference pose
        like = base if side == "left" else g.mirrored(reference)  # right arm: mirror image of the left
        found = column(side, sign * cfg.ready_along - cfg.shift, ready, like)   # in front of its own shoulder
        if not found:
            return None
        reference[g.SIDES[side]] = found[0][g.SIDES[side]]
        ready[g.SIDES[side]] = found[1][-1][g.SIDES[side]]

    # Out sideways, but swung back from the shoulder first: lifted straight out, the hanging hands
    # pass the tray's near face with their thumbs forward. Measured on the mesh from the robot's
    # real hanging pose (28 Nov), that way touched the tray at a 20 cm standoff, and on the robot the
    # right hand caught it on the way back, twice. Swung back first the gap stays that of the hanging
    # pose: 4.5 cm, and 2.1 cm or more with the robot 5 cm too close or turned 6 degrees.
    transit = [both_arms(ARM_BACK), both_arms(ARM_BACK_SIDE), both_arms(ARM_SIDE), both_arms(ARM_FOLD)]
    last = checker.route(transit[-1], ready)
    if last is None or not all(checker.clear_line(a, b, slab=True) for a, b in zip([g.PARK] + transit, transit)):
        return None
    segments, solved = [], {}
    sideways = {along: float(tray_point(cfg, along, cfg.inward, 0.0)[1]) for along in cfg.segments}   # robot's left = +
    for along in sorted(cfg.segments, key=lambda a: (sideways[a] < 0, abs(sideways[a]))):   # left arm first, inside out
        side = "left" if sideways[along] >= 0 else "right"
        entry = {"along": along, "side": side, "ok": False, "bottom": cfg.approach, "capacity": 0.0}
        like = reference
        if side == "right" and round(-sideways[along], 2) in solved:   # the mirror image of the left arm's answer
            like = with_arm(reference, g.mirrored(solved[round(-sideways[along], 2)]), "right")
        found = column(side, along, ready, like)
        if found:
            pose, up, bottom = found
            solved[round(sideways[along], 2)] = pose
            approach = with_arm(ready, up[-1], side)
            there = checker.route(ready, approach)
            if there is not None:
                entry.update(ok=True, there=there, back=there[-2::-1] + [ready], bottom=bottom,
                             down=[with_arm(ready, q, side) for q in up[-2::-1] + [pose]],
                             capacity=body.press_capacity(side, pose))
        segments.append(entry)
    return {"transit": transit + last, "ready": ready, "segments": segments}


BLOCK_HALF_WIDTH = 0.33375 + TRAY["outer_width"] / 2     # slab_env's frame: half the two-tray block, across


_LEADS = {}


def lead(body, cfg, on_top):
    """The arm model whose contact point leads this kind of sweep: the middle of the hand
    (cfg.sweep_contact) on top of the slab, where it reaches furthest; the wrist's underside
    (cfg.push_contact) for a push on a side face, which keeps the load off the fingers. In the
    robot-and-slab scene a push led by the middle of the hand put 30 N on the fingers and 46 N on
    the hand base; led by the wrist, nothing on the fingers and 24 N on the hand base."""
    want = cfg.sweep_contact if on_top else cfg.push_contact
    if want is None or abs(body.along - want) < 1e-9:
        return body
    key = (str(body.directory), body.face, round(want, 4))
    if key not in _LEADS:
        _LEADS[key] = g.Body(body.directory, body.face, along=want)
    return _LEADS[key]


def plan_sweep(body, checker, cfg, layout, sweep, rng, twist=None, on_top=None):
    """Arm poses for one sweep from slab_env.py: wrist down at a point, then along a line.

    `sweep` is (x, y, height above the rim, heading, length) in slab_env's tray-block frame, for
    the robot standing centred at the outer long side of the target tray. Returns the poses and
    the length the arm can actually cover, or raises Abort saying what is out of reach.
    `twist`: how far the waist may turn towards the working arm, radians (default: cfg's).
    `on_top`: whether the hand is on top of the slab (a drag) or beside it (a push); by default
    read off the height. After a push the hand is against the slab it has just moved, which the
    collision checker knows nothing about. So it leaves the way it came: back along its own
    track for BACK_OFF, straight up from there, then to the waiting pose. If it cannot go
    straight up there, it goes back along the whole sweep and out the way it came in.
    """
    if len(sweep) == 6:
        x, y, height, heading, length, height_end = sweep
    else:
        x, y, height, heading, length = sweep
        height_end = height
    on_top = max(height, height_end) > 0.06 if on_top is None else on_top
    body = lead(body, cfg, on_top)
    along, inward = -x, y + BLOCK_HALF_WIDTH - TRAY["rim_width"]          # facing +y, the robot's left is -x
    step = np.array([np.sin(heading), -np.cos(heading)])                   # per metre: (inward, along)
    yaw = np.radians(cfg.yaw_deg)
    dist_3d = float(np.hypot(length, height_end - height))
    dz_unit = (height_end - height) / dist_3d if dist_3d > 1e-6 else 0.0
    xy_unit = length / dist_3d if dist_3d > 1e-6 else 1.0
    direction = np.array([
        xy_unit * (np.cos(yaw) * step[0] - np.sin(yaw) * step[1]),
        xy_unit * (np.sin(yaw) * step[0] + np.cos(yaw) * step[1]),
        dz_unit,
    ])
    side = "left" if tray_point(cfg, along, inward, 0.0)[1] >= 0 else "right"
    ready, band = layout["ready"], np.radians(cfg.fingers_up_deg)
    point = lambda travelled, above: tray_point(cfg, along + travelled * step[1], inward + travelled * step[0], above)

    def climb(pose, travelled, h_from=None):
        h0 = height if h_from is None else h_from
        poses = []
        for above in np.arange(h0 + 0.01, cfg.sweep_approach + 1e-9, 0.01):
            pose, error, violation = body.solve(side, point(travelled, above), pose, fingers_up=band, bank=np.radians(8),
                                                posture=pose, iterations=60)
            if error > REACHED or violation > 0.02 or not checker.clear(pose):
                return None
            poses.append(with_arm(ready, pose, side))
        return poses

    twist = np.radians(cfg.sweep_twist_deg) if twist is None else twist    # the waist may turn towards the working arm
    def way_in(pose, travelled, h_from=None):
        """Knots from the waiting pose down to `pose`: straight down from above if the arm can do
        that, otherwise any clear path (the slab is not in the way of a path that ends on it)."""
        column = climb(pose, travelled, h_from=h_from)
        if column:
            above = checker.route(ready, column[-1])
            if above is not None:
                return above + column[-2::-1] + [with_arm(ready, pose, side)]
        return checker.route(ready, with_arm(ready, pose, side), slab=False)

    best = None
    for start in candidates(body, checker, cfg, side, point(0.0, height), ready, ready, rng, starts=32, twist=twist)[:6]:
        enter = way_in(start, 0.0, h_from=height)
        if enter is None:
            continue
        path, pose, covered, h_cur, trav_cur = [], start, 0.0, height, 0.0
        for s in np.arange(0.01, dist_3d + 1e-9, 0.01):
            frac = min(1.0, float(s) / max(dist_3d, 1e-6))
            trav = length * frac
            h_target = height + (height_end - height) * frac
            pose_next, error, violation = body.solve(side, point(trav, h_target), pose, fingers_up=band, bank=np.radians(8),
                                                     posture=pose, iterations=60)
            if error > REACHED or violation > 0.02 or not checker.clear(pose_next):
                break
            pose, covered, h_cur, trav_cur = pose_next, float(s), h_target, trav
            path.append(with_arm(ready, pose, side))
        if on_top or not path:
            leave = way_in(pose, trav_cur, h_from=h_cur)          # on top of the slab: straight up, as it came down
            leave = None if leave is None else leave[-2::-1] + [ready]
        else:
            kept = max(len(path) - 1 - int(round(BACK_OFF / 0.01)), 0)          # the track pose to back off to
            kept_frac = min(1.0, (0.01 * (kept + 1)) / max(dist_3d, 1e-6))
            column = climb(path[kept], length * kept_frac, h_from=height + (height_end - height) * kept_frac)
            above = checker.route(ready, column[-1]) if column else None
            if above is not None:
                leave = path[-2:kept:-1] + [path[kept]] + column + above[-2::-1] + [ready]
            else:
                leave = path[-2::-1] + enter[-2::-1] + [ready]
        if leave is not None and (best is None or covered > best["covered"]):
            best = {"side": side, "enter": enter, "along": path, "leave": leave, "covered": covered,
                    "direction": direction, "body": body}
        if best and best["covered"] >= dist_3d - 0.011:
            break
    if best is None:
        raise g.Abort(f"the {side} hand cannot get to the start of this sweep and away again")
    return best


def plan_bimanual_sweep(body, checker, cfg, layout, sweep, rng):
    """Arm poses for a mirrored two-hand sweep: left at (-|x|, y) and right at (+|x|, y),
    moving together by (dx, dy) with waist yaw fixed at 0 so both arms stay clear."""
    x, y, height, heading, length = sweep
    x_abs = abs(x)
    saved_twist = cfg.sweep_twist_deg
    cfg.sweep_twist_deg = 0.0
    try:
        left = plan_sweep(body, checker, cfg, layout, (-x_abs, y, height, heading, length), rng)
        right = plan_sweep(body, checker, cfg, layout, (x_abs, y, height, heading, length), rng)
    finally:
        cfg.sweep_twist_deg = saved_twist

    def combine(q_left_list, q_right_list):
        n = max(len(q_left_list), len(q_right_list))
        out = []
        for i in range(n):
            ql = q_left_list[min(i, len(q_left_list) - 1)]
            qr = q_right_list[min(i, len(q_right_list) - 1)]
            q = layout["ready"].copy()
            q[g.SIDES["left"]] = ql[g.SIDES["left"]]
            q[g.SIDES["right"]] = qr[g.SIDES["right"]]
            if not checker.clear(q):
                raise g.Abort("two-hand sweep caused arm-to-arm or tray collision")
            out.append(q)
        return out

    n_along = min(len(left["along"]), len(right["along"]))
    covered = min(left["covered"], right["covered"])
    return {
        "side": "both",
        "enter": combine(left["enter"], right["enter"]),
        "along": combine(left["along"][:n_along], right["along"][:n_along]) if n_along else [],
        "leave": combine(left["leave"], right["leave"]),
        "covered": covered,
        "direction": left["direction"],
        "body": left["body"],
    }


def _set_sim_fingers(player, side, grip_01):
    """Map continuous grip in [0, 1] to Inspire hand finger targets in simulation (0.05 open -> 1.30 closed)."""
    robot = getattr(player, "robot", None)
    if robot is None or not hasattr(robot, "model") or not hasattr(robot, "data"):
        return
    finger_val = float(np.clip(0.05 + 1.25 * float(grip_01), 0.0, 1.7))
    t_pitch = float(np.clip(finger_val * 0.40, -0.1, 0.6))
    t_yaw = float(np.clip(finger_val * 0.70, -0.1, 1.3))
    prefixes = ("L", "R") if side == "both" else ("L" if side == "left" else "R",)
    for p in prefixes:
        targets = {
            "index_proximal": finger_val,
            "middle_proximal": finger_val,
            "ring_proximal": finger_val,
            "pinky_proximal": finger_val,
            "thumb_proximal_pitch": t_pitch,
            "thumb_proximal_yaw": t_yaw,
        }
        for name, val in targets.items():
            full = f"{p}_{name}_joint"
            if hasattr(robot, "fingers") and hasattr(robot, "model"):
                try:
                    aid = robot.model.actuator(full).id
                    robot.data.ctrl[aid] = val
                except KeyError:
                    pass
                try:
                    jid = robot.model.joint(full).qposadr[0]
                    robot.data.qpos[jid] = val
                except KeyError:
                    pass


def run_sweep(player, body, cfg, plan_):
    """Play one planned sweep (single-arm or bimanual) from the waiting pose and come back to it."""
    body = plan_.get("body", body)                            # the arm model this sweep was planned with
    side = plan_["side"]
    sides = ("left", "right") if side == "both" else (side,)
    grip = plan_.get("grip", None)
    soft = np.ones(17)
    for s in sides:
        soft[g.SIDES[s]] = cfg.press_gain
    touches = [Touch(body, cfg, s, cfg.force) for s in sides]

    def touch_guard(q, q_des, kp):
        res = [t(q, q_des, kp) for t in touches]
        return max(r[0] for r in res), any(r[1] for r in res)

    waiting = player.target.copy()
    if grip is not None:
        _set_sim_fingers(player, side, 0.0)                   # open fingers on approach
    outcome = player.move(plan_["enter"], label="sweep down", speed=cfg.press_speed, gain=soft, guard=touch_guard, settle=0.3)
    result = {"side": side, "covered_cm": 0.0, "stopped": None}
    if grip is not None:
        result["grip"] = round(float(grip), 2)
    if outcome == "guard":
        result["stopped"] = "met resistance on the way down"
    elif plan_["along"]:
        if grip is not None:
            _set_sim_fingers(player, side, float(grip))       # curl fingers to policy grip [0..1]
        zero, peak = [], [0.0]
        limit = cfg.push_force * len(sides)

        def pushing(q, q_des, kp):                                 # stop if the slab pushes back too hard
            force = sum(-body.push_force(s, q, (kp * (q_des - q))[g.SIDES[s]], plan_["direction"]) for s in sides)
            if len(zero) < 10:
                zero.append(force)
                return 0.0, False
            peak[0] = max(peak[0], force - np.median(zero))
            return force - np.median(zero), force - np.median(zero) > limit

        lead = sides[0]
        start = body.contact(lead, player.robot.state()[0])[0]
        if player.move(plan_["along"], label="sweep", speed=cfg.press_speed, gain=soft, guard=pushing, settle=0.3) == "guard":
            result["stopped"] = "push force limit"
        result["covered_cm"] = round(100 * float(np.linalg.norm((body.contact(lead, player.robot.state()[0])[0] - start)[:2])), 1)
        result["peak_push_n"] = round(peak[0], 1)
    if grip is not None:
        _set_sim_fingers(player, side, 0.0)                   # release fingers before lifting off
    if result["stopped"]:
        player.back_to(waiting, label="sweep retreat", gain=soft)   # back the way it came
    else:
        player.move(plan_["leave"], label="sweep back", gain=soft)
    return result


def together(base, paths):
    """Knots for several arms moving at once. Knot i takes each arm's i-th pose; an arm whose path
    is shorter stays at its last pose, and one with no path stays as it is in `base`, which also
    gives every other joint. `paths` is a list of (side, knots)."""
    knots = []
    for index in range(max((len(path) for _, path in paths), default=0)):
        knot = np.array(base, float)
        for side, path in paths:
            if path:
                knot[g.SIDES[side]] = path[min(index, len(path) - 1)][g.SIDES[side]]
        knots.append(knot)
    return knots


def plan_sweeps(body, checker, cfg, layout, sweeps, roles, rng):
    """Arm poses for both hands sweeping at once, as slab_env.py does it with two hands.

    `sweeps` holds each hand's (x, y, height above the rim, heading, length), the left hand's
    first. `roles` says what each does: "move" (push or drag), "hold" (come down on the slab and
    press there while the other hand moves) or None (stay up). Each arm is planned on its own with
    the waist kept still, because the two cannot both have it turn their way; then the two arms'
    poses are checked together. Returns the two plans (None for a hand that stays up), each as
    plan_sweep gives it plus "role", or raises Abort.
    """
    plans = []
    for sweep, role in zip(sweeps, roles):
        if role is None:
            plans.append(None)
            continue
        x, y, height, heading, length = sweep
        plan = plan_sweep(body, checker, cfg, layout, (x, y, height, heading, length if role == "move" else 0.0), rng, twist=0.0)
        plan["role"] = role
        plans.append(plan)
    acting = [plan for plan in plans if plan]
    if not any(plan["role"] == "move" for plan in acting):
        raise g.Abort("neither hand moves in this sweep")
    if len({plan["side"] for plan in acting}) < len(acting):
        raise g.Abort("both sweeps fall to the same hand")
    ready = layout["ready"]
    down = together(ready, [(plan["side"], plan["enter"]) for plan in acting])
    along = together(down[-1], [(plan["side"], plan["along"]) for plan in acting])
    up = together((along or down)[-1], [(plan["side"], plan["leave"]) for plan in acting])
    for knot in down + along + up:
        if not checker.clear(knot):
            raise g.Abort("the two arms get in each other's way in this sweep")
    return plans


def run_sweeps(player, body, cfg, plans):
    """Play a planned two-hand sweep from the waiting pose and come back to it. Returns what happened.

    A holding hand comes down first and stops when it presses on the slab. The moving hands then
    come down together and sweep at the same pace; one that is done first stays where it is until
    the other has finished. They lift, and the holding hand lifts last. If a moving hand meets
    resistance on its way down, or the push on a hand passes cfg.push_force, both arms go back the
    way they came.
    """
    acting = [plan for plan in plans if plan]
    holds, movers = [p for p in acting if p["role"] == "hold"], [p for p in acting if p["role"] == "move"]
    soft = np.ones(17)
    for plan in acting:
        soft[g.SIDES[plan["side"]]] = cfg.press_gain
    waiting = player.target.copy()
    result = {"hands": {plan["side"]: {"role": plan["role"], "covered_cm": 0.0} for plan in acting}, "stopped": None}
    paths = lambda chosen, part: [(plan["side"], plan[part]) for plan in chosen]

    for plan in holds:                                            # meeting the slab is what a hold is for
        touch = Touch(plan.get("body", body), cfg, plan["side"], cfg.force)
        met = player.move(together(player.target, paths([plan], "enter")), label="hold down", speed=cfg.press_speed,
                          gain=soft, guard=touch, settle=0.3) == "guard"
        result["hands"][plan["side"]]["pressing"] = met

    touches = [Touch(plan.get("body", body), cfg, plan["side"], cfg.force) for plan in movers]

    def obstacle(q, q_des, kp):
        seen = [touch(q, q_des, kp) for touch in touches]
        return max(value for value, _ in seen), any(stop for _, stop in seen)

    if player.move(together(player.target, paths(movers, "enter")), label="sweep down", speed=cfg.press_speed, gain=soft,
                   guard=obstacle, settle=0.3) == "guard":
        result["stopped"] = "met resistance on the way down"
    elif any(plan["along"] for plan in movers):
        zero, peak = {plan["side"]: [] for plan in movers}, {plan["side"]: 0.0 for plan in movers}

        def pushing(q, q_des, kp):                                 # stop if the slab pushes back too hard on either hand
            worst, stop = 0.0, False
            for plan in movers:
                side = plan["side"]
                force = -plan.get("body", body).push_force(side, q, (kp * (q_des - q))[g.SIDES[side]], plan["direction"])
                if len(zero[side]) < 10:
                    zero[side].append(force)
                    continue
                net = force - np.median(zero[side])
                peak[side], worst, stop = max(peak[side], net), max(worst, net), stop or net > cfg.push_force
            return worst, stop

        starts = {plan["side"]: plan.get("body", body).contact(plan["side"], player.robot.state()[0])[0] for plan in movers}
        if player.move(together(player.target, paths(movers, "along")), label="sweep", speed=cfg.press_speed, gain=soft,
                       guard=pushing, settle=0.3) == "guard":
            result["stopped"] = "push force limit"
        now = player.robot.state()[0]
        for plan in movers:
            side = plan["side"]
            result["hands"][side]["covered_cm"] = round(100 * float(np.linalg.norm((plan.get("body", body).contact(side, now)[0] - starts[side])[:2])), 1)
            result["hands"][side]["peak_push_n"] = round(peak[side], 1)
    if result["stopped"]:
        player.back_to(waiting, label="sweep retreat", gain=soft)   # back the way they came
    else:
        player.move(together(player.target, paths(movers, "leave")), label="sweep back", gain=soft)
        if holds:
            player.move(together(player.target, paths(holds, "leave")), label="hold back", gain=soft)
    return result


def with_arm(base, pose, side):
    """`base` with one arm and the waist taken from `pose`: only that arm and the waist move."""
    out = np.array(base, float)
    out[:3], out[g.SIDES[side]] = pose[:3], pose[g.SIDES[side]]
    return out


class Touch:
    """The guard for one press: stops it at `limit` newtons and notes where resistance began.

    The force is estimated from how far the shoulder and elbow lag behind their commands. That
    lag also has causes that are not contact: joint friction and small errors in the gravity
    model, both of which repeat from run to run. `calibrate` records them along the same descent
    in free air, and `reference` (commanded height, force estimate) is that recording; it is
    subtracted here. Without it the readings at the outer press points drift by several newtons.

    A descent starts with a jump: the arm's gain has just been lowered, and for about 0.4 s the
    estimate reads 5 to 10 N low while the arm settles. So the first SETTLE samples are left out,
    the zero is the median of the next ZERO samples, and every reading is the median of the last
    WIDTH samples. On the robot's logs of 28 Nov (tools/touch_replay.py) free air then reads at
    most 1.8 N without a reference and 1.7 N with one, against 4.2 to 5.4 N when the zero was
    taken in the first 0.3 s, which also reported contact at the top of five descents out of eight.

    Meeting the slab is a reading above `contact_force`. Until the zero is known only a reading
    above `limit` with no zero taken off stops the descent. Heights are those of the arm's lowest
    point. Samples are 20 ms apart.
    """

    SETTLE, ZERO, WIDTH = 25, 25, 7

    def __init__(self, body, cfg, side, limit, reference=None):
        self.body, self.cfg, self.side, self.limit, self.reference = body, cfg, side, limit, reference
        self.trace, self.samples, self.zero, self.contact, self.where, self.peak = [], [], None, None, None, 0.0

    def lowest(self, q):
        """The arm's lowest point: (height above the rim top, position), from the joint angles."""
        point = self.body.lowest(self.side, q)
        return point[2] - self.cfg.rim_height - self.cfg.height_offset, point

    def __call__(self, q, q_des, kp):
        raw = self.body.press_force(self.side, q, (kp * (q_des - q))[g.SIDES[self.side]])
        commanded = self.body.contact(self.side, q_des)[0][2]
        self.samples.append((commanded, raw))
        if self.reference is not None:                           # heights fall during a press: flip for interp
            raw -= float(np.interp(commanded, self.reference[0][::-1], self.reference[1][::-1]))
        self.trace.append(raw)
        reading = float(np.median(self.trace[-self.WIDTH:]))
        if len(self.trace) < self.SETTLE + self.ZERO:
            return 0.0, len(self.trace) >= self.WIDTH and reading > self.limit
        if self.zero is None:
            self.zero = float(np.median(self.trace[self.SETTLE:]))
        force = reading - self.zero
        self.peak = max(self.peak, force)
        if self.contact is None and force > self.cfg.contact_force:
            self.contact, self.where = self.lowest(q)
        return force, force > self.limit


def signature(cfg):
    """The settings a free-air recording depends on; it is only reused when they all match."""
    keys = ("rim_height", "standoff", "shift", "yaw_deg", "height_offset", "face", "segments", "inward", "approach",
            "overpress", "press_gain", "press_speed", "lean_deg", "fingers_up_deg", "ready_along")
    return json.dumps({key: getattr(cfg, key) for key in keys}, sort_keys=True)


def run_pass(player, body, cfg, layout, pause, limit, hold, references=None):
    """Play the pass with a force limit per press. Returns one result per press point.

    `references` maps a press point to its free-air recording. With limit = infinity nothing stops
    the descent, which is how `calibrate` makes those recordings (returned under "free_air").
    """
    results = []
    player.move(layout["transit"], label="transit")
    pause("Arms are over the tray.")
    for segment in layout["segments"]:
        name, side = f"{segment['along']:+.2f}", segment["side"]
        if not segment["ok"]:
            results.append({"along": segment["along"], "side": side, "outcome": "out of reach"})
            continue
        soft = np.ones(17)
        soft[g.SIDES[side]] = cfg.press_gain
        touch = Touch(body, cfg, side, limit, (references or {}).get(name))
        truth = getattr(player.robot, "profile", None)            # the simulation knows the real answer
        before = truth() if truth else None
        player.move(segment["there"], label=f"approach {name}")
        outcome = player.move(segment["down"], label=f"press {name}", speed=cfg.press_speed, gain=soft,
                              guard=touch, settle=0.3)
        player.hold(hold, label=f"hold {name}", gain=soft)
        end, where = touch.lowest(player.robot.state()[0])
        after = truth() if truth else None
        player.back_to(segment["there"][-1], label=f"lift {name}", gain=soft)   # up the way it came down
        player.move(segment["back"], label=f"back {name}")
        result = {"along": segment["along"], "side": side,
                  "outcome": "force limit" if outcome == "guard" else "end of travel",
                  "contact_cm": None if touch.contact is None else round(100 * touch.contact, 1),
                  "end_cm": round(100 * end, 1), "peak_force_n": round(touch.peak, 1)}
        if not np.isfinite(limit):
            result["free_air"] = [[round(float(h), 4) for h, _ in touch.samples], [round(float(f), 3) for _, f in touch.samples]]
        if truth:                                                # the true surface under the same spots
            inward = lambda point: (point[0] - cfg.standoff) * np.cos(np.radians(cfg.yaw_deg)) - TRAY["rim_width"]
            met = None if touch.where is None else round(100 * before(inward(touch.where)), 1)
            result.update(sim_true_contact_cm=met, sim_true_end_cm=round(100 * after(inward(where)), 1))
        results.append(result)
    return results


def add_scene(cfg):
    """Scene builder for the simulation: two trays and a hinged stand-in for the slab."""
    def scene(root):
        world = root.find("worldbody")
        yaw = np.radians(cfg.yaw_deg)
        frame = ET.SubElement(world, "body", name="trays", pos=f"{cfg.standoff} {cfg.shift} 0",
                              quat=f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}")
        width, length, rim = TRAY["outer_width"], TRAY["outer_length"], TRAY["rim_width"]
        depth, back = TRAY["cavity_depth"], TRAY["backing_thickness"]

        def box(name, centre, size, rgba):                        # touched by the robot, not by each other
            ET.SubElement(frame, "geom", name=name, type="box", pos=" ".join(f"{v:.4f}" for v in centre),
                          size=" ".join(f"{v / 2:.4f}" for v in size), rgba=rgba, contype="0", conaffinity="1")

        for index, offset in enumerate((0.0, width + cfg.tray_gap), start=1):
            timber, osb, rail_z = "0.86 0.74 0.52 1", "0.80 0.70 0.45 1", cfg.rim_height - depth / 2
            box(f"tray{index}_backing", (offset + width / 2, 0, cfg.rim_height - depth - back / 2), (width, length, back), osb)
            box(f"tray{index}_near_rail", (offset + rim / 2, 0, rail_z), (rim, length, depth), timber)
            box(f"tray{index}_far_rail", (offset + width - rim / 2, 0, rail_z), (rim, length, depth), timber)
            for sign, end in ((-1, "right"), (1, "left")):
                box(f"tray{index}_end_rail_{end}", (offset + width / 2, sign * (length - rim) / 2, rail_z),
                    (TRAY["inner_width"], rim, depth), timber)

        # The slab stand-in: a rigid plate hinged along its far bottom edge, near edge raised. A
        # position motor with a torque cap holds it up; TrayScene lowers the motor's target whenever
        # the plate is pushed down, so the plate gives way at about cfg.sim_seat_force newtons on the
        # press line and stays where it is left. It checks the control logic, not the material.
        plate, mass = TRAY["inner_width"] - 0.010, 0.5
        lever = TRAY["inner_width"] - 0.005 - cfg.inward
        hold = mass * 9.81 * plate / 2 + cfg.sim_seat_force * lever
        hinge = ET.SubElement(frame, "body", name="slab", pos=f"{rim + TRAY['inner_width'] - 0.005:.4f} 0 {cfg.rim_height - depth:.4f}")
        ET.SubElement(hinge, "joint", name="slab_hinge", type="hinge", axis="0 1 0", range="0 0.5", damping="1")
        ET.SubElement(hinge, "geom", name="slab", type="box", pos=f"{-plate / 2:.4f} 0 {depth / 2:.4f}",
                      size=f"{plate / 2:.4f} {TRAY['inner_length'] / 2 - 0.005:.4f} {depth / 2:.4f}",
                      mass=str(mass), rgba="0.62 0.50 0.36 1", contype="0", conaffinity="1")
        ET.SubElement(root.find("actuator"), "position", name="slab_hold", joint="slab_hinge", kp="3000", kv="60",
                      forcerange=f"{-hold:.3f} {hold:.3f}")
        if cfg.slab_on_top is not None:
            # Where a slab that still lies on the rims may be: over the first tray, up to
            # cfg.slab_on_top towards the robot beyond the tray's edge, 20 cm either way along it.
            # Only the collision checker sees this box; the simulated robot passes through it.
            reach, top = cfg.slab_on_top, depth + 0.03
            zone = ET.SubElement(frame, "body", name="slab_zone")
            ET.SubElement(zone, "geom", name="slab_zone", type="box", rgba="0.62 0.50 0.36 0.15", contype="0", conaffinity="0",
                          pos=f"{(width - reach) / 2:.4f} 0 {cfg.rim_height + top / 2:.4f}",
                          size=f"{(width + reach) / 2:.4f} {TRAY['inner_length'] / 2 + 0.20:.4f} {top / 2:.4f}")
    return scene


class TrayScene(g.SimRobot):
    """SimRobot plus the trays, keeping track of every contact that is not a wrist or hand on the slab."""

    def __init__(self, directory, cfg, viewer=False):
        super().__init__(directory, add_scene(cfg), viewer=viewer, fingers=cfg.sim_fingers, face=cfg.face)
        self.cfg = cfg
        self.hinge = self.model.joint("slab_hinge").qposadr[0]
        self.holder = self.model.actuator("slab_hold").id
        self.plate, self.depth = TRAY["inner_width"] - 0.010, TRAY["cavity_depth"]
        angle = 0.0
        for _ in range(20):                                       # near top edge `sim_proud` above the rim
            angle = np.arcsin(np.clip((cfg.sim_proud + self.depth * (1 - np.cos(angle))) / self.plate, 0, 1))
        self.data.qpos[self.hinge] = self.data.ctrl[self.holder] = angle
        mujoco.mj_forward(self.model, self.data)
        self.unwanted, self.touched, self.slab_force, self.label = {}, set(), 0.0, ""
        if cfg.command in ("calibrate", "touch", "stance", "sweep"):   # empty tray; a sweep is checked in free air here
            self.model.geom_conaffinity[self.model.geom("slab").id] = 0
            self.model.geom_rgba[self.model.geom("slab").id, 3] = 0
        waist = self.model.body("waist_yaw_link").id
        self.upper = {"trays", "slab"}                            # contacts among the fixed legs do not matter
        for body in range(self.model.nbody):
            parent = body
            while parent not in (0, waist):
                parent = self.model.body_parentid[parent]
            if parent == waist:
                self.upper.add(self.model.body(body).name)

    def profile(self):
        """The slab's true top surface as it is now: a function from `inward` (metres from the near
        inner face) to height above the rim."""
        angle = float(self.data.qpos[self.hinge])

        def height(inward):
            along_plate = (inward - (TRAY["inner_width"] - 0.005) - self.depth * np.sin(angle)) / np.cos(angle)
            return float(-along_plate * np.sin(angle) + self.depth * np.cos(angle) - self.depth)
        return height

    def surface(self, inward):
        return self.profile()(inward)

    def tick(self):
        super().tick()
        if self.data.qpos[self.hinge] < self.data.ctrl[self.holder] - 0.01:      # pushed down: it stays down
            self.data.ctrl[self.holder] = self.data.qpos[self.hinge] + 0.002
        for body_a, geom_a, body_b, geom_b, force in self.contacts():
            pair = {body_a, body_b}
            if abs(force) < 0.5 or not pair & self.upper - {"trays", "slab"}:
                continue
            robot = [name for name in pair if name not in ("slab", "trays")]
            hand = [name for name in robot if name[:2] in ("L_", "R_") or name.endswith(("wrist_yaw_link", "wrist_pitch_link"))]
            if "slab" in pair and hand:
                self.touched.add(hand[0])                           # the contact we want
                self.slab_force = max(self.slab_force, abs(force))
            elif len(hand) == 2 and hand[0][0].lower() == hand[1][0].lower():
                continue                                            # inside one hand's own model
            else:
                key = tuple(sorted(f"{b}:{geom}" if b in ("trays", "slab") else b
                                   for b, geom in ((body_a, geom_a), (body_b, geom_b))))
                self.unwanted.setdefault(key, self.label)


def read_state(robot):
    """Print what the robot reports for the joints this tool commands (read-only)."""
    state = robot.raw
    print(f"mode_machine {state.mode_machine}   mode_pr {state.mode_pr}   tick {state.tick}")
    print(f"{'joint':24s}{'slot':>5s}{'q deg':>9s}{'tau est':>9s}{'temp':>7s}")
    for name in g.JOINTS:
        motor = state.motor_state[g.MOTOR_INDEX[name]]
        print(f"{name:24s}{g.MOTOR_INDEX[name]:5d}{np.degrees(motor.q):9.1f}{motor.tau_est:9.2f}{motor.temperature[0]:7d}")
    print("\nNothing was commanded.")


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("preview", "pass", "probe", "calibrate", "ready", "touch", "stance", "sweep", "state"))
    parser.add_argument("along", nargs="?", type=float, default=0.3, help="touch: where along the edge, metres from the tray centre")
    parser.add_argument("--config", type=Path, help="JSON file with any of the options below")
    parser.add_argument("--robot", metavar="INTERFACE", help="Run on the robot through this network interface")
    parser.add_argument("--domain", type=int, default=0, help="DDS domain: 0 is the real robot, 1 the stand-in (tools/fake_g1.py)")
    parser.add_argument("--model-dir", help="Organizers' inspire-hand-dfq directory")
    parser.add_argument("--viewer", action="store_true", help="Simulation: open a window")
    parser.add_argument("--yes", action="store_true", help="Robot: do not ask before each stage")
    where = parser.add_argument_group("where the tray is, relative to the robot")
    where.add_argument("--rim-height", type=float, default=0.798, help="Rim top above the floor, metres")
    where.add_argument("--standoff", type=float, default=0.20, help="Pelvis centre to the tray's outer face, metres")
    where.add_argument("--shift", type=float, default=0.0, help="Tray centre to the robot's left, metres")
    where.add_argument("--yaw-deg", type=float, default=0.0, help="Tray turned anticlockwise seen from above")
    where.add_argument("--height-offset", type=float, default=0.0, help="Added to every height: set it so that probing the rail reads 0")
    where.add_argument("--face", choices=("back", "palm"), default="back", help="Which side of the hand presses")
    what = parser.add_argument_group("what the pass does")
    what.add_argument("--segments", type=lambda text: [float(v) for v in text.split(",") if v.strip()],
                      default=[0.12, 0.30, -0.12, -0.30], help="Press points along the edge, metres")
    what.add_argument("--inward", type=float, default=0.06, help="Press point inside the near inner face, metres")
    what.add_argument("--approach", type=float, default=0.15, help="Height above the rim before each press, metres")
    what.add_argument("--overpress", type=float, default=0.02, help="How far below the rim the wrist aims, metres")
    what.add_argument("--slab-on-top", type=float, default=None, metavar="METRES", help="The slab still lies on the rims and may "
                      "hang this far over the tray's edge towards the robot: arms keep clear of where it may be, except to sweep it")
    what.add_argument("--force", type=float, default=20.0, help="Force at which a press stops, newtons")
    what.add_argument("--probe-force", type=float, default=6.0, help="probe: force at which a touch stops, newtons")
    what.add_argument("--contact-force", type=float, default=3.0, help="Force that counts as having met the slab, newtons")
    what.add_argument("--press-gain", type=float, default=1.0, help="Stiffness of the pressing arm, 1 = normal")
    what.add_argument("--press-speed", type=float, default=0.15, help="Joint speed while pressing, rad/s")
    what.add_argument("--speed", type=float, default=0.5, help="Joint speed otherwise, rad/s")
    what.add_argument("--hold", type=float, default=1.0, help="Seconds to keep pressing at the end of each press")
    what.add_argument("--lean-deg", type=float, default=12.0, help="Forward lean of the waist during the pass")
    what.add_argument("--fingers-up-deg", type=float, nargs=2, default=[0.0, 15.0], metavar=("LOW", "HIGH"),
                      help="How far above level the fingers may point while pressing")
    what.add_argument("--ready-along", type=float, default=0.25, help="Where each arm waits: this far to its side of the robot, metres")
    what.add_argument("--above", type=float, default=0.03, help="touch: hand height above the rim, metres")
    move = parser.add_argument_group("sweep: one move from slab_env.py, in its tray-block frame (see `slab_env.py act`)")
    move.add_argument("--x", type=float, default=0.0, help="Where the wrist comes down, along the trays, metres")
    move.add_argument("--y", type=float, default=-0.60, help="Where it comes down, across; the outer rail is at -0.64")
    move.add_argument("--height", type=float, default=0.03, help="Wrist underside above the rim, metres")
    move.add_argument("--heading-deg", type=float, default=90.0, help="Direction of the move: 90 is away from the robot")
    move.add_argument("--length", type=float, default=0.10, help="How far, metres")
    move.add_argument("--push-force", type=float, default=25.0, help="Force along the move at which it stops, newtons")
    move.add_argument("--sweep-approach", type=float, default=0.18, help="Height above the rim before and after, metres")
    move.add_argument("--sweep-twist-deg", type=float, default=30.0, help="Waist twist allowed to reach a sweep")
    move.add_argument("--sweep-contact", type=float, default=0.07, help="Part of the hand that leads a sweep on top of the "
                      "slab: metres from the hand base towards the fingers (0.07 is the middle of the hand; presses use the wrist)")
    move.add_argument("--push-contact", type=float, default=-0.02, help="The same for a push on a side face (-0.02 is the "
                      "underside of the wrist, which keeps the load off the fingers)")
    sim = parser.add_argument_group("simulation only")
    sim.add_argument("--tray-gap", type=float, default=0.05, help="Gap between the two trays, metres")
    sim.add_argument("--sim-proud", type=float, default=0.06, help="How high the slab's near edge starts, metres")
    sim.add_argument("--sim-seat-force", type=float, default=12.0, help="Force that pushes the stand-in slab down, newtons")
    sim.add_argument("--sim-fingers", type=float, default=1.4, help="Finger motor targets: 0 open, 1.7 closed")
    first, _ = parser.parse_known_args(argv)
    if first.config:
        parser.set_defaults(**json.loads(first.config.read_text()))
    return parser.parse_args(argv)


def report(results):
    for r in results:
        if r["outcome"] == "out of reach":
            print(f"{r['along']:+.2f} {r['side']:>5s}: out of reach")
            continue
        met = "never met resistance" if r["contact_cm"] is None else f"met the slab at {r['contact_cm']:+5.1f} cm"
        line = (f"{r['along']:+.2f} {r['side']:>5s}: {met}, stopped at {r['end_cm']:+5.1f} cm "
                f"({r['outcome']}, up to {r['peak_force_n']:.0f} N)")
        if "sim_true_end_cm" in r:
            met = "-" if r["sim_true_contact_cm"] is None else f"{r['sim_true_contact_cm']:+.1f}"
            line += f"   [true: {met} and {r['sim_true_end_cm']:+.1f} cm]"
        print(line)
    print("Heights are of the pressed surface relative to the rim top.")


def main(argv=None):
    cfg = parse(sys.argv[1:] if argv is None else argv)
    on_robot = cfg.robot is not None and cfg.command != "preview"
    if cfg.command == "state":
        if not on_robot:
            raise SystemExit("state needs --robot INTERFACE")
        read_state(g.RealRobot(cfg.robot, cfg.domain))
        return 0

    directory = g.model_directory(cfg.model_dir)
    body = g.Body(directory, cfg.face)
    if cfg.command == "touch":
        cfg.segments = [cfg.along]
    if cfg.command == "stance":
        cfg.segments = [STANCE_ALONG, -STANCE_ALONG]
    scene = TrayScene(directory, cfg, viewer=cfg.viewer and not on_robot)
    layout = plan(body, Checker(scene, cfg), cfg)
    if layout is None:
        raise SystemExit("No clear way to bring the arms over the tray from here. Stand closer (--standoff), "
                         "lean more (--lean-deg) or move --ready-along towards the middle.")
    print(f"{'point':>7s} {'arm':>6s} {'reach':>13s} {'lowest':>8s} {'can push':>9s}")
    for s in layout["segments"]:
        print(f"{s['along']:+7.2f} {s['side']:>6s} {'ok' if s['ok'] else 'out of reach':>13s} "
              f"{100 * s['bottom']:+5.0f} cm {s['capacity']:7.0f} N")
    print("lowest: how far the hand can go relative to the rim top. can push: force at which an arm joint "
          "reaches its torque limit in the model.\n")

    robot = g.RealRobot(cfg.robot, cfg.domain) if on_robot else scene
    reference_file = g.REPO / "runs" / f"free-air-{'robot' if on_robot else 'sim'}.json"
    reference_file.parent.mkdir(exist_ok=True)
    references = None
    if reference_file.is_file() and cfg.command in ("preview", "pass", "probe"):
        recording = json.loads(reference_file.read_text())
        if recording["signature"] == signature(cfg):
            references = {name: (np.array(h), np.array(f)) for name, (h, f) in recording["points"].items()}
    if cfg.command in ("preview", "pass", "probe"):
        print("Using the free-air reference from `calibrate`.\n" if references else
              "No matching free-air reference: run `calibrate` with these settings first, or expect the force and "
              "contact readings to drift, most at the outer points.\n")
    player = g.Player(robot, body, speed=cfg.speed)

    def pause(message):
        if on_robot and not cfg.yes:
            input(f"{message} Enter to go on, Ctrl-C to go back and stop. ")

    results, problem = [], None
    try:
        pause(f"About to take over the arms for '{cfg.command}'. They go out sideways first: 0.75 m free on both sides?")
        player.engage()
        transit = layout["transit"]
        if cfg.command == "ready":
            player.move(transit, label="transit")
            pause("Arms are over the tray.")
            player.hold(2.0)
        elif cfg.command == "touch":
            segment = layout["segments"][0]
            if not segment["ok"]:
                raise g.Abort(f"the point at {cfg.along:+.2f} m is out of reach")
            above = segment["there"][-1]
            edge, error, _ = body.solve(segment["side"], tray_point(cfg, cfg.along, 0.0, cfg.above), above,
                                        fingers_up=np.radians(cfg.fingers_up_deg), bank=np.radians(8), posture=above)
            if error > REACHED:
                raise g.Abort("the hover point over the near inner edge is out of reach")
            pause("The wrist will go down to just above the rim. Is the tray EMPTY?")
            player.move(transit, label="transit")
            player.move(segment["there"] + [edge], label="touch", speed=0.25)
            pause(f"The {cfg.face} of the {segment['side']} hand should be over the near inner edge, {100 * cfg.above:.0f} cm "
                  f"above the rim, {100 * cfg.along:+.0f} cm along it. Measure the offsets.")
            player.hold(2.0)
        elif cfg.command == "stance":
            hovers = []
            for segment in layout["segments"]:
                if not segment["ok"]:
                    raise g.Abort(f"the point at {segment['along']:+.2f} m is out of reach")
                above = segment["there"][-1]
                edge, error, _ = body.solve(segment["side"], tray_point(cfg, segment["along"], 0.0, cfg.above), above,
                                            fingers_up=np.radians(cfg.fingers_up_deg), bank=np.radians(8), posture=above)
                if error > REACHED:
                    raise g.Abort("a hover point over the near inner edge is out of reach")
                hovers.append((segment, edge))
            pause("Each wrist will go down to just above the rim in turn. Is the tray EMPTY?")
            player.move(transit, label="transit")
            offsets = {}
            for segment, edge in hovers:
                side = segment["side"]
                player.move(segment["there"] + [edge], label=f"stance {side}", speed=0.25)
                if on_robot and not cfg.yes:
                    while side not in offsets:
                        typed = input(f"The underside of the {side} wrist should be over the near INNER edge, {100 * cfg.above:.0f} cm above "
                                      f"the rim. How far is it from that edge, in cm? (+ further into the tray, - towards the robot) ")
                        try:
                            offsets[side] = float(typed.replace(",", ".")) / 100
                        except ValueError:
                            print("A number, please: for example 0, 1.5 or -2")
                else:
                    player.hold(1.0)
                player.back_to(transit[-1], label=f"stance {side} back")
            if len(offsets) == 2:
                standoff, yaw = stance_from_offsets(cfg, offsets["left"], offsets["right"])
                off = (standoff - cfg.standoff, yaw - cfg.yaw_deg)
                results.append({"left_cm": 100 * offsets["left"], "right_cm": 100 * offsets["right"],
                                "standoff": round(standoff, 3), "yaw_deg": round(yaw, 1)})
                print(f"\nThe robot stands {100 * abs(off[0]):.1f} cm {'closer to' if off[0] < 0 else 'further from'} the tray than "
                      f"assumed and is turned {abs(off[1]):.1f} degrees {'to its left' if off[1] < 0 else 'to its right'} of square.")
                if abs(off[0]) > STANCE_OK[0] or abs(off[1]) > STANCE_OK[1]:
                    problem = (f"the stance is off by more than {100 * STANCE_OK[0]:.1f} cm or {STANCE_OK[1]:.1f} degrees: stand the robot "
                               f"again and repeat, or run everything with --standoff {standoff:.3f} --yaw-deg {yaw:.1f}")
                else:
                    print("That is within what the plan allows for. Do not move the robot's feet from here on.")
        elif cfg.command == "sweep":
            sweep = (cfg.x, cfg.y, cfg.height, np.radians(cfg.heading_deg), cfg.length)
            hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)      # sweeps lead with the hand, not the wrist
            planned = plan_sweep(hand, Checker(scene, cfg), cfg, layout, sweep, np.random.default_rng(0))
            print(f"{planned['side']} hand; the arm can cover {100 * planned['covered']:.0f} of {100 * cfg.length:.0f} cm")
            player.move(transit, label="transit")
            pause("Arms are over the tray. Next: the sweep.")
            swept = run_sweep(player, hand, cfg, planned)
            print(f"swept {swept['covered_cm']:.0f} cm" + (f", stopped: {swept['stopped']}" if swept["stopped"] else "")
                  + (f", push up to {swept['peak_push_n']:.0f} N" if "peak_push_n" in swept else ""))
        elif cfg.command == "calibrate":
            pause("The arms will go down to seated height at every press point. Is the tray EMPTY?")
            results = run_pass(player, body, cfg, layout, pause, limit=np.inf, hold=0.0)
            if all("free_air" in r for r in results):
                recording = {"signature": signature(cfg), "points": {f"{r['along']:+.2f}": r.pop("free_air") for r in results}}
                reference_file.write_text(json.dumps(recording))
                print(f"Free-air reference saved: {reference_file.name}")
        elif cfg.command == "probe":
            results = run_pass(player, body, cfg, layout, pause, cfg.probe_force, 0.0, references)
        else:
            results = run_pass(player, body, cfg, layout, pause, cfg.force, cfg.hold, references)
    except (g.Abort, KeyboardInterrupt) as stop:
        problem = str(stop) or "stopped from the keyboard"
        print(f"\nSTOPPED: {problem}\nGoing back the way the arms came.")
    finally:
        player.release()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = g.REPO / "runs" / f"{stamp}-{cfg.command}-{'robot' if on_robot else 'sim'}"
        player.save(base.with_suffix(".npz"))

    if cfg.command == "stance" and problem and "stance is off" in problem:
        print(f"\nNOT READY: {problem}")
    if cfg.command not in ("calibrate", "stance"):
        report(results)
    summary = {"settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cfg).items()},
               "results": results, "stopped": problem}
    failed = problem is not None or any(r.get("outcome") == "out of reach" for r in results)
    if not on_robot:
        errors = [abs(r[a] - r[b]) for r in results if "sim_true_end_cm" in r
                  for a, b in (("contact_cm", "sim_true_contact_cm"), ("end_cm", "sim_true_end_cm"))
                  if r[a] is not None and r[b] is not None and r["outcome"] == "force limit"]
        summary["sim"] = {"slab_surface_after_cm": round(100 * robot.surface(cfg.inward), 1),
                          "peak_hand_force_on_slab_n": round(robot.slab_force, 1),
                          "touched_slab_with": sorted(robot.touched),
                          "height_error_cm": [round(e, 1) for e in errors],
                          "unwanted_contacts": [" / ".join(pair) for pair in robot.unwanted]}
        print(f"\nSimulation: slab surface at the press line now {100 * robot.surface(cfg.inward):+.1f} cm; largest hand force "
              f"on it {robot.slab_force:.0f} N; touched it with {', '.join(sorted(robot.touched)) or 'nothing'}.")
        if errors:
            print(f"Touch heights against the true surface, for presses that ended on the slab: mean error "
                  f"{np.mean(errors):.1f} cm, worst {max(errors):.1f} cm.")
        if robot.unwanted:
            print("Contacts that should not happen:")
            for pair, label in robot.unwanted.items():
                print(f"  {pair[0]}  with  {pair[1]}  (first during '{label}')")
            failed = True
        else:
            print("No contact other than wrists and hands on the slab.")
        robot.close()
    base.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"Run saved: {base.with_suffix('.npz').relative_to(g.REPO)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

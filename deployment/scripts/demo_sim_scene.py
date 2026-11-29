#!/usr/bin/env python3
"""End-to-end demo without a robot: synthetic room with the mock-up, a slab, floor and walls.

The robot (SimBackend) walks to a goal next to the box with walk_to, localized by the EKF from noisy
absolute fixes (stand-in for ArUco) + odometry. Every step a lidar scan and a depth frame are rendered
from the TRUE pose and go through the real code: boxfit.fit_box -> box placed in the world ->
slab.estimate -> height map + fill. Opens the rerun viewer with the standard layout.

    uv run scripts/demo_sim_scene.py [--no-spawn] [--duration 25]
"""
import argparse
import math
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from g1 import G1Robot  # noqa: E402
from g1 import slab as slabmod  # noqa: E402
from g1.boxfit import BOX_H, BOX_L, BOX_W, fit_box  # noqa: E402
from g1.geometry import MID360_RPY, MID360_XYZ, T_2d, T_TORSO_OPT, T_rpy, inv, pose2d  # noqa: E402
from g1.localizer import tag_R  # noqa: E402
from g1.slab import CAV_D, RIM  # noqa: E402
from policies import WalkToPolicy  # noqa: E402

FX, FY, CX, CY, W, H = 607.88, 608.11, 428.70, 247.30, 848, 480
TORSO_Z = 0.77                      # torso origin above the floor when standing
BOX_TOP = 0.80                      # rim top above the floor


def build_world(box_world, rng):
    """Surface points in the WORLD frame (z = 0 floor). Returns (points, per-point surface id)."""
    bx, by, byaw = box_world

    def sample(n, x0, x1, y0, y1, zf):
        x = rng.uniform(x0, x1, n); y = rng.uniform(y0, y1, n)
        return np.stack([x, y, zf(x, y) + rng.normal(0, 0.003, n)], 1)

    local = [
        sample(60000, 0, BOX_L, 0, BOX_W, lambda x, y: np.where((x > RIM) & (x < BOX_L - RIM) & (y > RIM) & (y < BOX_W - RIM), -CAV_D, 0.0)),
        sample(40000, 0.10, 0.75, 0.08, 0.54, lambda x, y: np.where(x < 0.45, 0.035, -0.015)),            # slab, left part proud
        sample(8000, 0, BOX_L, -0.001, 0.001, lambda x, y: rng.uniform(-BOX_H, 0, len(x))),                # near side face
        sample(8000, 0, BOX_L, BOX_W - 0.001, BOX_W + 0.001, lambda x, y: rng.uniform(-BOX_H, 0, len(x))),
        sample(4000, -0.001, 0.001, 0, BOX_W, lambda x, y: rng.uniform(-BOX_H, 0, len(x))),
        sample(4000, BOX_L - 0.001, BOX_L + 0.001, 0, BOX_W, lambda x, y: rng.uniform(-BOX_H, 0, len(x))),
        sample(30000, -0.1, BOX_L + 0.1, -0.1, BOX_W + 0.1, lambda x, y: np.full_like(x, -BOX_H - 0.02)),  # table top around
    ]
    P = np.concatenate(local)
    P[:, 2] += BOX_TOP
    Tb = T_2d(bx, by, byaw)
    P = (Tb[:3, :3] @ P.T).T + Tb[:3, 3]
    floor = np.stack([rng.uniform(-3, 6, 120000), rng.uniform(-4, 5, 120000), rng.normal(0, 0.004, 120000)], 1)
    walls = np.concatenate([
        np.stack([np.full(20000, 6.0), rng.uniform(-4, 5, 20000), rng.uniform(0, 2.5, 20000)], 1),
        np.stack([rng.uniform(-3, 6, 20000), np.full(20000, 5.0), rng.uniform(0, 2.5, 20000)], 1),
        np.stack([rng.uniform(-3, 6, 20000), np.full(20000, -4.0), rng.uniform(0, 2.5, 20000)], 1),
    ])
    return np.concatenate([P, floor, walls])


def render_lidar(world_pts, true_pose, rng, n=20000):
    """Points in the TORSO frame as the Mid-360 would see them: range < 8 m, random subset, 1 cm noise."""
    T_world_torso = T_2d(*true_pose, z=TORSO_Z)
    M = inv(T_world_torso)
    pts = (M[:3, :3] @ world_pts.T).T + M[:3, 3]
    # lidar origin is the mount; keep the asymmetric vertical FOV roughly: -7..+52 deg below horizontal when upside down
    rel = pts - np.array(MID360_XYZ)
    r = np.linalg.norm(rel, axis=1)
    elev = np.degrees(np.arcsin(np.clip(rel[:, 2] / np.maximum(r, 1e-6), -1, 1)))
    keep = (r > 0.3) & (r < 8.0) & (elev > -52) & (elev < 7)
    idx = np.flatnonzero(keep)
    if len(idx) > n:
        idx = rng.choice(idx, n, replace=False)
    out = pts[idx] + rng.normal(0, 0.01, (len(idx), 3))
    intensity = np.full((len(out), 1), 50.0, np.float32)
    return np.hstack([out.astype(np.float32), intensity])


def render_depth(world_pts, true_pose, rng):
    M = inv(T_2d(*true_pose, z=TORSO_Z) @ T_TORSO_OPT)
    Po = (M[:3, :3] @ world_pts.T).T + M[:3, 3]
    z = Po[:, 2]
    ok = (z > 0.15) & (z < 4.0)
    u = np.round(Po[ok, 0] / z[ok] * FX + CX).astype(int)
    v = np.round(Po[ok, 1] / z[ok] * FY + CY).astype(int)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.zeros((H, W), np.uint16)
    zz = (z[ok][inb] * 1000 * (1 + rng.normal(0, 0.004, inb.sum()))).astype(np.uint16)
    idx = v[inb] * W + u[inb]
    order = np.argsort(-zz)
    depth.reshape(-1)[idx[order]] = zz[order]
    rgb = np.zeros((H, W, 3), np.uint8)
    d = depth.astype(np.float32)
    rgb[..., 1] = np.clip(255 - d / 12, 0, 255).astype(np.uint8)
    rgb[depth == 0] = 20
    return rgb, depth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-spawn", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--save", default="logs/demo_sim_scene.rrd")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    box_world = (2.2, 0.6, math.radians(20))            # the mock-up in the "tag" world frame
    world_pts = build_world(box_world, rng)
    # goal: 0.40 m off the near long side, centred, facing the box (box frame (0.655, -0.40, 90 deg))
    Tg = T_2d(*box_world) @ T_2d(0.655, -0.40, math.radians(90))
    goal = pose2d(Tg)
    start_true = (0.0, 0.0, math.radians(10))            # odom frame == world frame shifted by this

    r = G1Robot(backend="sim", hz=50, save=a.save, spawn=not a.no_spawn, lidar=False, box_fit=True, slab=True,
                goal=goal, app_id="g1_demo")
    r.assume_world_is_odom = False
    r.log.text("synthetic scene: box, slab, floor, walls. fixes = truth + noise at 2 Hz, odom exact")
    pol = WalkToPolicy(goal=goal)
    o = r.wait_ready(); pol.reset(o)

    def true_pose(odom):
        return pose2d(T_2d(*start_true) @ T_2d(*odom))

    t0 = time.time(); last_fix = -1e9; last_sense = -1e9
    T_lidar = T_rpy(MID360_XYZ, MID360_RPY)
    while time.time() - t0 < a.duration:
        o = r.observe()
        tp = true_pose(o.odom_xyyaw)
        # absolute fix at 2 Hz (ArUco stand-in): truth + 3 cm / 1.5 deg noise, only when the box is < 3 m away
        if o.t - last_fix > 0.5 and math.hypot(tp[0] - box_world[0], tp[1] - box_world[1]) < 3.5:
            last_fix = o.t
            z = (tp[0] + rng.normal(0, 0.03), tp[1] + rng.normal(0, 0.03), tp[2] + rng.normal(0, math.radians(1.5)))
            acc = r.localizer.update_fix(z, R=tag_R(1.5))
            r.log.aruco(o, [], z, acc, r.localizer)
        if o.t - last_sense > 0.2:
            last_sense = o.t
            # lidar: torso frame -> stored as the raw sensor frame would be (log expects the mount transform)
            scan_torso = render_lidar(world_pts, tp, rng)
            Ti = inv(T_lidar)
            raw = scan_torso.copy(); raw[:, :3] = (Ti[:3, :3] @ scan_torso[:, :3].T).T + Ti[:3, 3]
            o.lidar = raw
            r.log.lidar(o)
            prior = None
            if r.box_world is not None and r.localizer.have_fix:
                prior = pose2d(inv(T_2d(*r.localizer.pose())) @ T_2d(*r.box_world))[2]
            fit = fit_box(scan_torso[:, :3], prior_yaw=prior)
            if fit is not None and fit.quality > 0.3:
                r.last_box = fit
                if r.box_world is None and r.localizer.have_fix:
                    r.box_world = pose2d(T_2d(*r.localizer.pose()) @ T_2d(*fit.origin))
                    r.log.text(f"box placed from lidar at {tuple(round(v, 3) for v in r.box_world)} (truth {tuple(round(v, 3) for v in box_world)})")
                elif r.box_world is not None:
                    zb = pose2d(T_2d(*r.box_world) @ inv(T_2d(*fit.origin)))
                    s_ = 0.02 + 0.02 * math.hypot(fit.x, fit.y)
                    r.localizer.update_fix(zb, R=np.diag([s_ * s_, s_ * s_, math.radians(1.5) ** 2]) / max(fit.quality, 0.3))
            r.log.box(o, fit, r.box_world)
            # camera
            rgb, depth = render_depth(world_pts, tp, rng)
            o.rgb, o.depth = rgb, depth
            r.log.cam(o, (FX, FY, CX, CY))
            if r.box_world is not None and r.localizer.have_fix:
                est = slabmod.estimate(depth, (FX, FY, CX, CY), r.localizer.pose(), r.box_world, z_off_prior=r._z_off_prior)
                if est is not None:
                    r.last_slab = est; r._z_off_prior = est.z_off
                    r.log.slab(o, est, r.box_world)
        if r.localizer.have_fix:
            o.world_xyyaw = r.localizer.pose(); o.fix_fresh = not r.localizer.stale()
        r.log.pose(o, r.localizer)
        act = pol.act(o)
        r.act(act)
        if pol.done and r.last_slab is not None and o.t - t0 > 5:
            pass
        time.sleep(0.02)
    e = r.last_slab
    tb = pose2d(inv(T_2d(*box_world)) @ T_2d(*tp)); eb = pose2d(inv(T_2d(*box_world)) @ T_2d(*r.localizer.pose()))
    print(f"arrived={pol.done}  true pose in box frame {tuple(round(v, 2) for v in tb)}  ekf {tuple(round(v, 2) for v in eb)}  goal {tuple(round(v, 2) for v in (0.655, -0.40, math.radians(90)))}")
    if e: print("slab stats", e.stats, "z_off", round(e.z_off, 3), "n_rim", e.n_rim)
    print(f"final pose err: {math.hypot(r.localizer.pose()[0] - tp[0], r.localizer.pose()[1] - tp[1]) * 100:.1f} cm")
    if r.box_world:
        print(f"box world est {tuple(round(v, 3) for v in r.box_world)}  truth {tuple(round(v, 3) for v in box_world)}")
    if e:
        print(f"slab: fill {e.fill_frac:.2f} proud {e.proud_frac:.2f} seen {e.seen_frac:.2f} rect {tuple(round(v, 2) for v in e.rect) if e.rect else None}")
    r.close()


if __name__ == "__main__":
    main()

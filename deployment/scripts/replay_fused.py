"""Offline fused replay: tray (box) and slab tracking from everything in a recording.

    uv run python scripts/replay_fused.py logs/tags_walk_03.rrd --tags config/tags_box.json
    uv run rerun logs/tags_walk_03_fused.rrd

World frame = box frame (config/tags_box.json: origin near-left outer top corner, z = 0 rim top).
Robot pose = EKF (g1/localizer.py):
  predict  odometry (rt/odommodestate) with realistic noise: walk03 showed ~30 % distance error, ~2 % yaw
  update   ArUco: ONE PnP over all corners of all visible tags (per-fix sigma from tag count / range)
           lidar: box rectangle fit after LEVELLING the scan with torso roll/pitch (IMU + waist joints +
                  a constant offset measured against the tags); yaw branch (box is symmetric) from the EKF
Torso tilt for lidar/depth = IMU roll/pitch + waist roll/pitch + TILT_OFFSET.
Depth: logged as a 3D cloud under the camera (placed by the fused pose), and fed to g1/slab.py for the
slab height map / outline when the box is in view.
"""
import argparse
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rerun as rr  # noqa: E402
import rerun.blueprint as rrb  # noqa: E402

from g1 import slab as slabmod  # noqa: E402
from g1.aruco import ArucoLocalizer  # noqa: E402
from g1.boxfit import BOX_H, BOX_L, BOX_W, fit_box  # noqa: E402
from g1.geometry import MID360_RPY, MID360_XYZ, T, T_2d, T_rpy, T_TORSO_OPT, inv, pose2d, quat_xyzw, rpy_to_R  # noqa: E402
from g1.localizer import Localizer  # noqa: E402

TILT_OFFSET = (math.radians(-0.7), math.radians(4.0))   # (roll, pitch) torso tilt vs IMU+waist, from walk03 tags
FACING_BOX_YAW = math.pi / 2                             # torso yaw when facing the near side (+y): hint before 1st fix


def secs(v):
    return v.total_seconds() if hasattr(v, "total_seconds") else float(v)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def open_rrd(path):
    src = Path(path).resolve()
    s = socket.socket(); s.bind(("", 0)); port = s.getsockname()[1]; s.close()
    tmp = src.parent / f".replay_{port}"; tmp.mkdir(exist_ok=True)
    try:
        os.link(src, tmp / src.name)
    except OSError:
        shutil.copy2(src, tmp / src.name)
    srv = subprocess.Popen(["rerun", "server", "-d", f"src={tmp}", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    from rerun.catalog import CatalogClient
    for _ in range(60):
        try:
            ds = CatalogClient(f"rerun+http://localhost:{port}").get_dataset(name="src"); break
        except Exception:
            time.sleep(0.5)
    else:
        srv.terminate(); sys.exit("rerun server did not come up")

    def close():
        srv.terminate(); shutil.rmtree(tmp, ignore_errors=True)
    return ds, close


def series(ds, ent, col_suffix="Scalars:scalars"):
    tb = ds.filter_contents(ent).reader(index="t").to_arrow_table()
    col = next(c for c in tb.column_names if c.endswith(col_suffix))
    t, v = [], []
    for a, b in zip(tb.column("t").to_pylist(), tb.column(col).to_pylist()):
        if b is not None:
            t.append(secs(a)); v.append([float(x) for x in b])
    return np.array(t), np.array(v)


class Interp:
    def __init__(self, t, v, angle_cols=()):
        self.t, self.v, self.ang = t, v, set(angle_cols)

    def __call__(self, t):
        k = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        a, b = self.v[k - 1], self.v[k]
        w = float(np.clip((t - self.t[k - 1]) / max(self.t[k] - self.t[k - 1], 1e-9), 0, 1))
        out = a + w * (b - a)
        for c in self.ang:
            out[c] = a[c] + w * wrap(b[c] - a[c])
        return out


# ---------------------------------------------------------------- tags
def tag_world_corners(loc, i):
    Tw = loc.tags[i]; o = loc.obj(i).astype(float)
    return (Tw[:3, :3] @ o.T).T + Tw[:3, 3]


def tags_fix(loc, rgb, K, intr):
    """-> (T_world_torso 4x4, n_tags, mean range, rms px, sightings) or None. One PnP over all tag corners,
    seeded with the best single-tag solution (closest tag, IPPE + tilt check from g1/aruco.py)."""
    sight = [s for s in loc.detect(rgb, intr) if s.id in loc.tags and s.reproj_err < 3.0]
    if not sight:
        return None
    s0 = min(sight, key=lambda s: s.dist)
    T_wt = loc.tags[s0.id] @ inv(T_TORSO_OPT @ s0.T_opt_tag)
    rng = float(np.mean([s.dist for s in sight]))
    if len(sight) == 1:
        return T_wt, 1, rng, s0.reproj_err, sight
    W = np.concatenate([tag_world_corners(loc, s.id) for s in sight]); P = np.concatenate([s.corners for s in sight]).astype(np.float64)
    T_ow = inv(T_wt @ T_TORSO_OPT)
    rv, _ = cv2.Rodrigues(T_ow[:3, :3]); tv = T_ow[:3, 3].reshape(3, 1).copy()
    ok, rv, tv = cv2.solvePnP(W, P, K, None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return T_wt, 1, rng, s0.reproj_err, sight
    Rm, _ = cv2.Rodrigues(rv)
    proj, _ = cv2.projectPoints(W, rv, tv, K, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - P) ** 2, 1))))
    return inv(T(Rm, tv.flatten())) @ inv(T_TORSO_OPT), len(sight), rng, rms, sight


# ---------------------------------------------------------------- lidar
def lidar_torso_in_box(f, yaw_hint):
    """BoxFit (levelled torso frame) -> torso (x, y, yaw) in the box frame, yaw branch nearest yaw_hint."""
    best = None
    for y in (f.yaw, f.yaw + math.pi):
        c, s = math.cos(y), math.sin(y)
        z = pose2d(inv(T_2d(f.x - c * BOX_L / 2 + s * BOX_W / 2, f.y - s * BOX_L / 2 - c * BOX_W / 2, y)))
        if best is None or abs(wrap(z[2] - yaw_hint)) < abs(wrap(best[2] - yaw_hint)):
            best = z
    return best


from g1.slabtrack import (CELL, GX0, GX1, GY0, GY1, RIM, SLAB_L, SLAB_T, SLAB_W, TABLE_Z, WALL_CLEAR,  # noqa: E402,F401
                          WALL_TOL, HeightMap, fit_slab, rim_level)


def log_slab(hm, t, fit):
    live = hm.live(t)
    z = hm.z
    img = np.full(z.shape + (3,), 30, np.uint8)
    vv = np.clip((z[live] + SLAB_T) / (SLAB_T + 0.10), 0, 1)          # cavity base blue -> rim green -> 10 cm proud red
    img[live] = np.stack([255 * vv, 255 * (1 - np.abs(vv - 0.5) * 2), 255 * (1 - vv)], 1).astype(np.uint8)
    for m in (hm.rim,):
        edge = m & ~np.roll(m, 1, 0) | m & ~np.roll(m, 1, 1) | m & ~np.roll(m, -1, 0) | m & ~np.roll(m, -1, 1)
        img[edge] = (255, 255, 255)
    rr.log("slab/heightmap", rr.Image(img[::-1]))
    with np.errstate(invalid="ignore"):
        rims = []
        for sel in (hm.rim & (hm.Y < RIM), hm.rim & (hm.Y > BOX_W - RIM), hm.rim & (hm.X < RIM), hm.rim & (hm.X > BOX_L - RIM)):
            zz = z[live & sel & (np.abs(z) < 0.08)]
            rims.append(float(np.median(zz)) * 100 if len(zz) > 20 else float("nan"))
    rr.log("stats/slab/rim_cm", rr.Scalars(rims))            # near, far, left, right rim top height (should be 0)
    m = live & (np.abs(hm.X - BOX_L / 2) < BOX_L / 2 + 0.3)
    P = np.stack([hm.X[m], hm.Y[m], z[m]], 1)
    rr.log("world/tray/map", rr.Points3D(P, radii=0.004, colors=img[m]))
    if fit is None or "cx" not in fit:
        rr.log("world/tray/slab", rr.Clear(recursive=True))
        if fit:
            rr.log("stats/slab/seen", rr.Scalars([fit["seen"]]))
        return
    R3 = rpy_to_R(math.radians(fit["tilt_v"]), -math.radians(fit["tilt_u"]), fit["yaw"])
    rr.log("world/tray/slab", rr.Transform3D(translation=[fit["cx"], fit["cy"], fit["top"]], rotation=rr.Quaternion(xyzw=quat_xyzw(R3))))
    rr.log("world/tray/slab/block", rr.Boxes3D(centers=[[0, 0, -SLAB_T / 2]], half_sizes=[[SLAB_L / 2, SLAB_W / 2, SLAB_T / 2]], colors=[[255, 230, 80]],
                                               labels=[f"slab {'IN TRAY ' if fit.get('in_tray') else ''}top {fit['top']*100:+.1f} cm vs rim, offset {fit['dx']*100:+.1f}/{fit['dy']*100:+.1f} cm, yaw {math.degrees(fit['yaw']):+.1f}"]))
    rr.log("stats/slab/top_cm", rr.Scalars([fit["top"] * 100]))
    rr.log("stats/slab/offset_cm", rr.Scalars([fit["dx"] * 100, fit["dy"] * 100]))
    rr.log("stats/slab/yaw_tilt_deg", rr.Scalars([math.degrees(fit["yaw"]), fit["tilt_u"], fit["tilt_v"]]))
    rr.log("stats/slab/seen", rr.Scalars([fit["seen"], fit["covered"]]))
    rr.log("stats/slab/in_tray", rr.Scalars([1.0 if fit.get("in_tray") else 0.0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rrd")
    ap.add_argument("--tags", default="config/tags_box.json")
    ap.add_argument("--out")
    ap.add_argument("--depth-every", type=int, default=3, help="use every Nth depth frame (cloud + slab)")
    ap.add_argument("--lidar-q", type=float, default=0.4, help="min lidar box-fit quality used as a measurement")
    ap.add_argument("--odom-sigma", type=float, default=0.30, help="odometry position noise per metre walked")
    ap.add_argument("--map-sigma", type=float, default=0.08, help="only map depth while the pose sigma (m) is below this")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--no-tags", action="store_true")
    ap.add_argument("--t0", type=float, default=0.0); ap.add_argument("--t1", type=float, default=1e9)
    a = ap.parse_args()
    src = Path(a.rrd).resolve()
    out = Path(a.out) if a.out else src.with_name(src.stem + "_fused.rrd")

    ds, close = open_rrd(src)
    try:
        print("reading", src.name, flush=True)
        pin = ds.filter_contents("obs/cam").reader(index=None).to_arrow_table().to_pydict()
        M = np.array(pin["/obs/cam:Pinhole:image_from_camera"][0][0]).reshape(3, 3).T
        intr = (float(M[0, 0]), float(M[1, 1]), float(M[0, 2]), float(M[1, 2]))
        K = np.array([[intr[0], 0, intr[2]], [0, intr[1], intr[3]], [0, 0, 1]])
        res = pin.get("/obs/cam:Pinhole:resolution")
        W_, H_ = (int(res[0][0][0]), int(res[0][0][1])) if res and res[0] else (848, 480)

        ot = ds.filter_contents("world/odom").reader(index="t").to_arrow_table().to_pydict()
        trk = next(k for k in ot if k.endswith("Transform3D:translation")); quk = next(k for k in ot if k.endswith("Transform3D:quaternion"))
        od = sorted((secs(t_), tv[0][0], tv[0][1], math.atan2(2 * (qv[0][3] * qv[0][2] + qv[0][0] * qv[0][1]), 1 - 2 * (qv[0][1] ** 2 + qv[0][2] ** 2)))
                    for t_, tv, qv in zip(ot["t"], ot[trk], ot[quk]) if tv is not None and qv is not None)
        od = np.array(od); odom = Interp(od[:, 0], od[:, 1:], angle_cols=(2,))
        rt, rv = series(ds, "obs/imu/rpy"); imu = Interp(rt, rv)
        wt, wv = series(ds, "obs/joints/q/waist"); waist = Interp(wt, wv)

        def tilt(t):
            r, w = imu(t), waist(t)                      # waist q = (yaw, roll, pitch)
            return r[0] + w[1] + TILT_OFFSET[0], r[1] + w[2] + TILT_OFFSET[1]

        tb = ds.filter_contents("obs/cam/rgb").reader(index="t").to_arrow_table()
        bc = next(c for c in tb.column_names if c.endswith("EncodedImage:blob"))
        cam_t = [secs(x) for x in tb.column("t").to_pylist()]; cam_b = tb.column(bc)
        ld = ds.filter_contents("obs/lidar").reader(index="t").to_arrow_table()
        lid_t = [secs(x) for x in ld.column("t").to_pylist()]; lid_p = ld.column("/obs/lidar:Points3D:positions")
        dd = ds.filter_contents("obs/cam/depth").reader(index="t").to_arrow_table()
        dep_t = [secs(x) for x in dd.column("t").to_pylist()]; dep_b = dd.column("/obs/cam/depth:DepthImage:buffer"); dep_f = dd.column("/obs/cam/depth:DepthImage:format")
        print(f"cam {len(cam_t)}  lidar {len(lid_t)}  depth {len(dep_t)}  odom {len(od)}", flush=True)

        ev = [(t, 0, i) for i, t in enumerate(cam_t)] + [(t, 1, i) for i, t in enumerate(lid_t)] + \
             [(t, 2, i) for i, t in enumerate(dep_t) if i % a.depth_every == 0]
        ev = sorted(e for e in ev if a.t0 <= e[0] <= a.t1)

        rr.init("g1_fused", recording_id=f"fused_{src.stem}")
        rr.save(str(out))
        rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(
            rrb.Spatial3DView(origin="world", name="tray (box frame)"),
            rrb.Vertical(
                rrb.Spatial2DView(origin="world/robot/torso/cam", name="camera", contents=["$origin/**"]),
                rrb.Spatial2DView(origin="slab/heightmap", name="slab height map"),
                rrb.TimeSeriesView(origin="stats/sigma", name="sigma (m, rad)"),
                rrb.TimeSeriesView(origin="stats/source", name="fixes by source"),
            ), column_shares=[3, 2]), collapse_panels=True))
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        # tray model: outer box, cavity, tags
        rr.log("world/tray/outer", rr.Boxes3D(centers=[[BOX_L / 2, BOX_W / 2, -BOX_H / 2]], half_sizes=[[BOX_L / 2, BOX_W / 2, BOX_H / 2]], colors=[[255, 180, 60]]), static=True)
        rr.log("world/tray/cavity", rr.Boxes3D(centers=[[BOX_L / 2, BOX_W / 2, -slabmod.CAV_D / 2]], half_sizes=[[slabmod.CAV_L / 2, slabmod.CAV_W / 2, slabmod.CAV_D / 2]], colors=[[160, 120, 60]]), static=True)
        rr.log("world/tray/floor", rr.Boxes3D(centers=[[BOX_L / 2, BOX_W / 2, -0.80]], half_sizes=[[1.8, 1.6, 0.0]], colors=[[90, 90, 90]]), static=True)
        loc = ArucoLocalizer(a.tags)
        for i, Tw in loc.tags.items():
            rr.log(f"world/tray/tags/{i}", rr.Transform3D(translation=Tw[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(Tw[:3, :3]))), static=True)
            rr.log(f"world/tray/tags/{i}/sq", rr.Boxes3D(half_sizes=[[loc.sizes.get(i, loc.size) / 2] * 2 + [0.001]], labels=[str(i)], colors=[[20, 20, 20]]), static=True)
        rr.log("world/robot/torso/cam", rr.Transform3D(translation=T_TORSO_OPT[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T_TORSO_OPT[:3, :3]))), static=True)
        rr.log("world/robot/torso/cam", rr.Pinhole(image_from_camera=K, resolution=[W_, H_], image_plane_distance=0.25), static=True)
        rr.log("world/robot/torso/camd", rr.Transform3D(translation=T_TORSO_OPT[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T_TORSO_OPT[:3, :3]))), static=True)
        rr.log("world/robot/torso/camd", rr.Pinhole(image_from_camera=np.diag([0.5, 0.5, 1.0]) @ K, resolution=[W_ // 2, H_ // 2], image_plane_distance=0.05), static=True)
        rr.log("world/robot/torso/axes", rr.TransformAxes3D(0.25), static=True)
        T_l = T_rpy(MID360_XYZ, MID360_RPY)
        rr.log("world/robot/torso/lidar", rr.Transform3D(translation=T_l[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T_l[:3, :3]))), static=True)
        for n, c in [("tags", [60, 220, 60]), ("lidar", [255, 140, 0]), ("rejected", [150, 150, 150])]:
            rr.log(f"stats/source/{n}", rr.SeriesPoints(colors=[c], names=[n], markers=["circle"], marker_sizes=[3]), static=True)
        rr.log("stats/sigma", rr.SeriesLines(names=["sx", "sy", "syaw"]), static=True)

        ekf = Localizer(sigma_d=a.odom_sigma, sigma_yaw_per_m=0.02, sigma_yaw_per_rad=0.03)
        z_torso = [None]               # torso height above the rim top, running estimate
        trail = []; stats = {"tags": 0, "lidar": 0, "rejected": 0, "slab": 0}; t_prev = None; last_log = 0.0
        hmap = HeightMap()
        slab_state = {"t_fit": -1e9, "prior": None}
        z_hist = []
        k_ev = 0

        def meas(z, R, t, kind):
            ok = ekf.update_fix(z, R=R, t=t)
            stats[kind if ok else "rejected"] += 1
            rr.log(f"world/meas/{kind}", rr.Points3D([[z[0], z[1], 0.0]], radii=0.025, colors=[[60, 220, 60] if kind == "tags" else [255, 140, 0]] if ok else [[150, 150, 150]]))
            rr.log(f"stats/source/{kind if ok else 'rejected'}", rr.Scalars([{"tags": 2, "lidar": 1}[kind]]))
            return ok

        for t, kind, i in ev:
            k_ev += 1
            rr.set_time("t", duration=t)
            if t_prev is not None:
                ekf.update_time(t - t_prev, sigma_xy_per_s=0.01, sigma_yaw_per_s=0.005)
            t_prev = t
            ekf.update_odom(tuple(odom(t)))
            roll, pitch = tilt(t)

            if kind == 0:                                           # ---- camera
                blob = cam_b[i].as_py()
                if blob is None:
                    continue
                raw = bytes(blob[0]) if isinstance(blob, list) else bytes(blob)
                rr.log("world/robot/torso/cam/rgb", rr.EncodedImage(contents=raw, media_type="image/jpeg"))
                if a.no_tags:
                    continue
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                r_ = tags_fix(loc, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, intr)
                if r_ is None:
                    rr.log("world/robot/torso/cam/aruco", rr.Clear(recursive=False))
                    continue
                T_wt, n, rng, rms, sight = r_
                rr.log("world/robot/torso/cam/aruco", rr.Boxes2D(mins=[s.corners.min(0) for s in sight], sizes=[np.ptp(s.corners, 0) for s in sight],
                                                                labels=[str(s.id) for s in sight], colors=[[60, 220, 60]]))
                z = pose2d(T_wt)
                z_hist.append(float(T_wt[2, 3])); z_torso[0] = float(np.median(z_hist[-50:]))
                s_xy = (0.015 + 0.02 * rng) if n >= 2 else (0.02 + 0.05 * rng)
                s_yaw = math.radians(1.0 if n >= 2 else 2.5)
                meas(z, np.diag([s_xy ** 2, s_xy ** 2, s_yaw ** 2]), t, "tags")

            elif kind == 1:                                         # ---- lidar
                v = lid_p[i].as_py()
                if v is None:
                    continue
                p_l = np.asarray(v, np.float32)
                p_t = (T_l[:3, :3] @ p_l.T).T + T_l[:3, 3]
                Rlev = rpy_to_R(roll, pitch, 0.0)
                p_lev = (Rlev @ p_t.T).T
                near = np.linalg.norm(p_l, axis=1) < 5.0
                pl = p_l[near][::2]
                zc = ((Rlev @ (T_l[:3, :3] @ pl.T + T_l[:3, 3:4])).T)[:, 2] + (z_torso[0] or 0.4)
                col = np.clip((zc + 0.85) / 1.0, 0, 1)
                rr.log("world/robot/torso/lidar/pts", rr.Points3D(pl, radii=0.006, colors=np.stack([255 * col, 80 + 100 * (1 - col), 255 * (1 - col)], 1).astype(np.uint8)))
                if a.no_lidar:
                    continue
                f = fit_box(p_lev)
                if f is None or f.quality < a.lidar_q:
                    continue
                hint = ekf.pose()[2] if ekf.have_fix else FACING_BOX_YAW
                z = lidar_torso_in_box(f, hint)
                if z_torso[0] is None or not z_hist:
                    z_torso[0] = -f.z_rim
                rng = math.hypot(f.x, f.y)
                s_xy = (0.05 + 0.04 * rng) / max(f.quality, 0.4)
                meas(z, np.diag([s_xy ** 2, s_xy ** 2, math.radians(5.0) ** 2]), t, "lidar")
                rr.log("world/meas/lidar_box", rr.Boxes3D(centers=[[BOX_L / 2, BOX_W / 2, -BOX_H / 2]], half_sizes=[[BOX_L / 2, BOX_W / 2, 0.002]], colors=[[255, 140, 0]]))

            else:                                                   # ---- depth
                if not ekf.have_fix:
                    continue
                b = dep_b[i].as_py()
                if b is None:
                    continue
                fm = dep_f[i].as_py(); fm = fm[0] if fm else None
                if fm is None:
                    continue
                depth = np.frombuffer(bytes(b[0] if isinstance(b, list) else b), np.uint16).reshape(fm["height"], fm["width"])
                rr.log("world/robot/torso/camd/depth", rr.DepthImage(depth[::2, ::2], meter=1000.0, colormap="turbo", point_fill_ratio=0.6))
                x, y, yaw = ekf.pose()
                sx, sy, _ = ekf.sigma() if hasattr(ekf, "sigma") else (0, 0, 0)
                near_box = -0.4 < x < BOX_L + 0.4 and -1.0 < y < BOX_W + 0.6
                if near_box and max(sx, sy) < a.map_sigma and z_torso[0] is not None:
                    T_wt3 = T_2d(x, y, yaw) @ T(rpy_to_R(roll, pitch, 0.0)); T_wt3[2, 3] = z_torso[0]
                    M_ = T_wt3 @ T_TORSO_OPT
                    po = slabmod.backproject(depth, intr, step=3, z_max=1.6)
                    pts = (M_[:3, :3] @ po.T).T + M_[:3, 3]
                    corr = rim_level(pts)
                    if corr is None:
                        stats["no_rim"] = stats.get("no_rim", 0) + 1
                        continue                       # no rim in view: height/tilt unknown to a few cm, skip
                    pts[:, 2] -= corr(pts[:, 0], pts[:, 1])
                    hmap.add(pts, t)
                    stats["slab"] += 1
                    if t - slab_state["t_fit"] > 1.0:
                        slab_state["t_fit"] = t
                        fit = fit_slab(hmap, t, slab_state["prior"])
                        log_slab(hmap, t, fit)
                        if fit is not None:
                            slab_state["prior"] = fit

            # ---- robot pose (every event, throttled to 20 Hz)
            if ekf.have_fix and t - last_log > 0.05:
                last_log = t
                x, y, yaw = ekf.pose()
                zt = z_torso[0] if z_torso[0] is not None else 0.4
                rr.log("world/robot", rr.Transform3D(translation=[x, y, zt], rotation=rr.RotationAxisAngle(axis=[0, 0, 1], radians=yaw)))
                rr.log("world/robot/torso", rr.Transform3D(rotation=rr.Quaternion(xyzw=quat_xyzw(rpy_to_R(roll, pitch, 0.0)))))
                trail.append([x, y, 0.0]); trail = trail[-400:]
                rr.log("world/trail", rr.LineStrips3D([trail], colors=[[80, 160, 255]], radii=0.004))
                if hasattr(ekf, "sigma"):
                    sx, sy, syaw = ekf.sigma()
                    rr.log("stats/sigma", rr.Scalars([sx, sy, syaw]))
                    rr.log("world/robot_sigma", rr.Ellipsoids3D(centers=[[x, y, 0.0]], half_sizes=[[2 * sx, 2 * sy, 0.005]], colors=[[80, 160, 255, 50]]))
            if k_ev % 2000 == 0:
                print(f"t {t:6.1f}s  {stats}", flush=True)
        print("done", stats)
        print(f"wrote {out}  ->  uv run rerun {out}")
    finally:
        close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run ArUco localization over the camera frames of an existing recording, offline.

    uv run scripts/replay_localize.py logs/run.rrd --tags config/tags_box.json [--out logs/run_loc.rrd] [--max 500]

Reads obs/cam/rgb (jpeg) + obs/cam pinhole from the .rrd through a local `rerun server`, detects tags,
and writes a NEW recording with the same recording id (so `rerun run.rrd run_loc.rrd` overlays them):
obs/cam/rgb/aruco boxes, obs/cam/tags/<id>, world/fix per frame, and a summary. Odometry is used if the
recording has world/odom (recordings before 28 Nov 11:00 do not), else fixes are logged unfused.
"""
import argparse
import json
import math
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
import cv2
import numpy as np
import rerun as rr

sys.path.insert(0, str(Path(__file__).parent.parent))
from g1.aruco import ArucoLocalizer  # noqa: E402
from g1.blueprint import default_blueprint  # noqa: E402
from g1 import slab as slabmod  # noqa: E402
from g1.boxdepth import fit_box_depth  # noqa: E402
from g1.geometry import T_2d, inv, pose2d, quat_xyzw  # noqa: E402
from g1.logger import RerunLogger  # noqa: E402
from g1.types import empty_obs  # noqa: E402
from g1.boxfit import BOX_H, BOX_L, BOX_W, fit_box  # noqa: E402
from g1.geometry import MID360_RPY, MID360_XYZ, T_rpy  # noqa: E402
from g1.geometry import quat_xyzw  # noqa: E402
from g1.localizer import Localizer  # noqa: E402


def fuse_pass(ds, a, T_l):
    """World frame := box frame (origin corner). Lidar fits -> EKF measurements; EKF pose + real depth -> slab map."""
    log = RerunLogger.__new__(RerunLogger)           # reuse the entity layout without re-initialising rerun
    log._trail = []; log.save_path = None
    fuse = Localizer(stale_s=5.0)
    box_world = (0.0, 0.0, 0.0)
    log.box(empty_obs(), None, box_world)            # static-ish outline at the origin
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("world/robot", rr.TransformAxes3D(0.3), static=True)
    rr.log("world/robot/xy", rr.SeriesLines(names=["x", "y", "yaw"]), static=True)
    rr.log("world/sigma", rr.SeriesLines(names=["sx", "sy", "syaw"]), static=True)
    rr.log("slab/fill", rr.SeriesLines(names=["fill", "proud", "seen"]), static=True)
    rr.log("slab/z", rr.SeriesLines(names=["z_mean", "z_max", "z_off"]), static=True)
    # lidar fits -> measurements, in time order
    ld = ds.filter_contents("obs/lidar").reader(index="t").to_arrow_table()
    lts = [t_.total_seconds() for t_ in ld.column("t").to_pylist()]; lpos = ld.column("/obs/lidar:Points3D:positions").to_pylist()
    rp = ds.filter_contents("obs/imu/rpy").reader(index="t").to_arrow_table()
    rts = np.array([t_.total_seconds() for t_ in rp.column("t").to_pylist()]); rpy = rp.column("/obs/imu/rpy:Scalars:scalars").to_pylist()
    dd = ds.filter_contents("obs/cam/depth").reader(index="t").to_arrow_table()
    dts = [t_.total_seconds() for t_ in dd.column("t").to_pylist()]; dbuf = dd.column("/obs/cam/depth:DepthImage:buffer").to_pylist(); dfmt = dd.column("/obs/cam/depth:DepthImage:format").to_pylist()
    pin = ds.filter_contents("obs/cam").reader(index=None).to_arrow_table().to_pydict()
    M = np.array(pin["/obs/cam:Pinhole:image_from_camera"][0][0]).reshape(3, 3).T
    intr = (float(M[0, 0]), float(M[1, 1]), float(M[0, 2]), float(M[1, 2]))
    events = [(t, "lidar", i) for i, t in enumerate(lts) if lpos[i] is not None] + [(t, "depth", i) for i, t in enumerate(dts) if dbuf[i] is not None]
    events.sort()
    if a.max:
        events = [e for e in events if e[0] <= lts[0] + a.max / 5.0]
    t_prev = None; n_meas = n_slab = 0; z_prior = None; t_last_slab = -1e9; prior_yaw = None
    fixes = []; trail = []; last_est = None; last_good = None; Q_MIN = 0.5
    o = empty_obs()
    for t, kind, i in events:
        if t_prev is not None:
            fuse.update_time(t - t_prev)
        t_prev = t; o.t = t
        if kind == "lidar":
            pts = np.asarray(lpos[i], dtype=np.float32); pts = (T_l[:3, :3] @ pts.T).T + T_l[:3, 3]
            if fuse.have_fix:
                prior_yaw = pose2d(inv(T_2d(*fuse.pose())) @ T_2d(*box_world))[2]
            f = fit_box(pts, prior_yaw=prior_yaw)
            if f is not None and f.quality >= Q_MIN:
                last_good = (t, f)
                z = pose2d(T_2d(*box_world) @ inv(T_2d(*f.origin)))         # torso in the box frame
                s_ = (0.03 + 0.02 * math.hypot(f.x, f.y)) / max(f.quality, 0.3)
                acc = fuse.update_fix(z, R=np.diag([s_ * s_, s_ * s_, math.radians(2.0) ** 2]), t=t)
                n_meas += 1; fixes.append((z[0], z[1], acc))
                rr.set_time("t", duration=t)
                rr.log("world/fix", rr.Points3D([[z[0], z[1], 0.0]], radii=0.03, colors=[[255, 80, 80] if acc else [120, 120, 120]]))
                rr.log("world/fix_innovation", rr.Scalars([fuse.last_innovation[0], fuse.last_innovation[1]]))
            if fuse.have_fix:
                o.world_xyyaw = fuse.pose(); o.fix_fresh = not fuse.stale(t)
                log.pose(o, fuse); trail.append(fuse.pose())
        elif kind == "depth" and t - t_last_slab >= 0.2:
            # close range: box pose from the DEPTH cloud itself (rim/base planes), then the slab map in that frame
            t_last_slab = t
            fm = dfmt[i][0]; buf = dbuf[i][0] if isinstance(dbuf[i], list) else dbuf[i]
            depth = np.frombuffer(bytes(buf), np.uint16).reshape(fm["height"], fm["width"])
            k = int(np.argmin(np.abs(rts - t))); r_ = rpy[k] if rpy[k] is not None else [0, 0, 0]
            r_ = r_[0] if isinstance(r_[0], (list, tuple)) else r_
            r_ = (float(r_[0]), float(r_[1]), 0.0)
            fd = fit_box_depth(depth, intr, rpy=r_)
            est = None
            rr.set_time("t", duration=t)
            if fd is not None:
                ox, oy, yaw = fd.origin
                rr.log("obs/box_depth", rr.Transform3D(translation=fd.T_torso_box[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(fd.T_torso_box[:3, :3]))))
                rr.log("obs/box_depth/outline", rr.Boxes3D(centers=[[BOX_L / 2, BOX_W / 2, -BOX_H / 2]], half_sizes=[[BOX_L / 2, BOX_W / 2, BOX_H / 2]], colors=[[80, 220, 255]], labels=[f"depth box {fd.surface} q{fd.quality:.2f} tilt {fd.tilt_deg:.0f}"]))
                rr.log("obs/box_depth/fit", rr.Scalars([ox, oy, yaw, fd.quality, fd.tilt_deg]))
                if fd.quality >= 0.5:
                    z = pose2d(T_2d(*box_world) @ inv(T_2d(ox, oy, yaw)))
                    s_ = 0.04 / max(fd.quality, 0.5)
                    acc = fuse.update_fix(z, R=np.diag([s_ * s_, s_ * s_, math.radians(3.0) ** 2]), t=t)
                    n_meas += 1; fixes.append((z[0], z[1], acc))
                    rr.log("world/fix", rr.Points3D([[z[0], z[1], 0.0]], radii=0.03, colors=[[80, 220, 255] if acc else [120, 120, 120]]))
                est = slabmod.estimate(depth, intr, T_box_opt=fd.T_box_opt(r_), z_off_prior=0.0)
            if est is not None:
                z_prior = est.z_off; n_slab += 1; last_est = est
                log.slab(o, est, box_world)
    _fuse_summary_png(fixes, trail, fuse, last_est, Path(a.rrd).with_name(Path(a.rrd).stem + "_fuse.png"))
    print(f"fuse: {n_meas} lidar measurements into the EKF, {n_slab} depth frames -> slab map; final pose {tuple(round(v, 2) for v in fuse.pose())} sigma {tuple(round(v, 3) for v in fuse.sigma())}")


def _fuse_summary_png(fixes, trail, fuse, est, path):
    import cv2
    from g1.boxfit import BOX_L, BOX_W
    from g1.slab import CAV_D
    R, N = 2.5, 700
    img = np.zeros((N, N, 3), np.uint8)
    def px(x, y): return int((x + 0.6) / (2 * R) * (N - 1) + N * 0.1), int((R - y) / (2 * R) * (N - 1))
    for r_ in (0.5, 1.0, 1.5, 2.0):
        cv2.circle(img, px(0, 0), int(r_ / (2 * R) * (N - 1)), (40, 40, 40), 1)
    cv2.rectangle(img, px(0, 0), px(BOX_L, BOX_W), (60, 180, 255), 2)
    cv2.putText(img, "box (origin corner at 0,0)", (px(0, BOX_W)[0], px(0, BOX_W)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 180, 255), 1)
    for x, y, acc in fixes:
        cv2.circle(img, px(x, y), 2, (90, 90, 255) if acc else (90, 90, 90), -1)
    pts = np.array([px(x, y) for x, y, _ in trail], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (255, 160, 60), 2)
    if fuse.have_fix:
        x, y, yaw = fuse.pose(); sx, sy, _ = fuse.sigma()
        cv2.ellipse(img, px(x, y), (max(2, int(2 * sx / (2 * R) * N)), max(2, int(2 * sy / (2 * R) * N))), 0, 0, 360, (255, 220, 120), 1)
        cv2.arrowedLine(img, px(x, y), px(x + 0.3 * math.cos(yaw), y + 0.3 * math.sin(yaw)), (255, 255, 255), 2)
    cv2.putText(img, f"red = lidar fixes ({len(fixes)}), orange = EKF pose, ellipse = 2 sigma, final sigma {fuse.sigma()[0]*100:.0f} cm", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    tiles = [img]
    if est is not None:
        h = est.hmap; hm = np.full(h.shape + (3,), 30, np.uint8); seen = ~np.isnan(h)
        v = np.clip((h[seen] + CAV_D) / (CAV_D + 0.08), 0, 1)
        hm[seen] = np.stack([255 * (1 - v), 255 * (1 - np.abs(v - 0.5) * 2), 255 * v], 1).astype(np.uint8)     # BGR: blue=base .. red=proud
        hm = cv2.resize(hm[::-1], (N, int(N * h.shape[0] / h.shape[1])), interpolation=cv2.INTER_NEAREST)
        pad = np.zeros((N - hm.shape[0], N, 3), np.uint8)
        cv2.putText(pad, f"last height map: seen {est.seen_frac:.0%}  fill {est.fill_frac:.0%}  proud {est.proud_frac:.0%}  z_off {est.z_off:+.3f}  n_rim {est.n_rim}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(pad, "blue = cavity base (-11.6 cm), yellow = rim level, red = 8 cm proud, dark = unseen", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
        tiles.append(np.concatenate([hm, pad], 0))
    cv2.imwrite(str(path), np.concatenate(tiles, 1)); print("summary", path)


def free_port():
    s = socket.socket(); s.bind(("", 0)); p = s.getsockname()[1]; s.close(); return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rrd")
    ap.add_argument("--tags", help="tag layout json (required unless --no-tags)")
    ap.add_argument("--out")
    ap.add_argument("--max", type=int, default=0, help="stop after this many frames (0 = all)")
    ap.add_argument("--spawn", action="store_true")
    ap.add_argument("--box", action="store_true", help="also fit the mock-up rectangle in every logged lidar scan")
    ap.add_argument("--no-tags", action="store_true", help="skip the camera/ArUco pass (lidar only)")
    ap.add_argument("--fuse", action="store_true", help="world = box frame: EKF over lidar box fits (time-based predict, no odom needed), real depth -> slab height map")
    a = ap.parse_args()
    src = Path(a.rrd).resolve()
    out = Path(a.out) if a.out else src.with_name(src.stem + "_loc.rrd")

    from rerun.catalog import CatalogClient
    port = free_port()
    import os, shutil
    tmp = src.parent / f".replay_{port}"; tmp.mkdir(exist_ok=True)     # rerun server skips symlinks: hardlink beside the file
    link = tmp / src.name
    if not link.exists():
        try:
            os.link(src, link)
        except OSError:
            shutil.copy2(src, link)
    srv = subprocess.Popen(["rerun", "server", "-d", f"src={tmp}", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                c = CatalogClient(f"rerun+http://localhost:{port}"); ds = c.get_dataset(name="src"); break
            except Exception:
                time.sleep(0.5)
        else:
            sys.exit("rerun server did not come up")
        seg = ds.segment_ids()
        rec_id = str(seg[0]) if seg else None
        print(f"recording {src.name}  segment {rec_id}")

        rr.init("g1_insulate", recording_id=rec_id, spawn=a.spawn)
        rr.save(str(out))
        rr.send_blueprint(default_blueprint())      # older recordings carry a layout that hides obs/box, world/*
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        if a.box:
            T_l = T_rpy(MID360_XYZ, MID360_RPY)
            ld = ds.filter_contents("obs/lidar").reader(index="t").to_arrow_table()
            lts = ld.column("t").to_pylist(); lpos = ld.column("/obs/lidar:Points3D:positions").to_pylist()
            n_scan = n_hit = 0; fits = []; t_last_fit = -1e9
            for t_, P in zip(lts, lpos):
                if P is None:
                    continue
                if a.max and n_scan >= a.max:
                    break
                n_scan += 1
                pts = np.asarray(P, dtype=np.float32)
                pts = (T_l[:3, :3] @ pts.T).T + T_l[:3, 3]
                f = fit_box(pts)
                tsec = t_.total_seconds() if hasattr(t_, "total_seconds") else float(t_)
                rr.set_time("t", duration=tsec)
                if f is not None and f.quality > 0.3:
                    n_hit += 1; fits.append((f.x, f.y, f.yaw)); t_last_fit = tsec
                    rr.log("obs/box", rr.Transform3D(translation=[f.x, f.y, f.z_rim - BOX_H / 2], rotation=rr.RotationAxisAngle(axis=[0, 0, 1], radians=f.yaw)))
                    rr.log("obs/box/outline", rr.Boxes3D(half_sizes=[[BOX_L / 2, BOX_W / 2, BOX_H / 2]], colors=[[255, 180, 60]], labels=[f"lidar box q{f.quality:.2f} {f.size[0]:.2f}x{f.size[1]:.2f}"]))
                    rr.log("obs/box/fit", rr.Scalars([f.x, f.y, f.yaw, f.quality]))
                # no Clear: the last fit stays visible until the next one (fits are sparse at 1-2 m)
            print(f"lidar: {n_hit} box fits (q>0.3) in {n_scan} scans" + (f", centre spread x {np.std([f[0] for f in fits]):.2f} y {np.std([f[1] for f in fits]):.2f} m" if fits else ""))
        if a.fuse:
            fuse_pass(ds, a, T_rpy(MID360_XYZ, MID360_RPY))
        if a.no_tags:
            print(f"wrote {out}  ->  uv run rerun {src} {out}")
            return
        if not a.tags:
            sys.exit("--tags LAYOUT.json needed unless --no-tags")
        pin = ds.filter_contents("obs/cam").reader(index=None).to_arrow_table().to_pydict()   # static rows need index=None
        fl = pin.get("/obs/cam:Pinhole:image_from_camera") or []
        res = pin.get("/obs/cam:Pinhole:resolution") or []
        if not fl:
            sys.exit("no obs/cam pinhole in this recording (no camera logged)")
        M = np.array(fl[0][0]).reshape(3, 3).T if np.array(fl[0][0]).size == 9 else np.array(fl[0][0])
        intr = (float(M[0, 0]), float(M[1, 1]), float(M[0, 2]), float(M[1, 2]))
        print("intrinsics", [round(v, 1) for v in intr])

        tbl = ds.filter_contents("obs/cam/rgb").reader(index="t").to_arrow_table()
        cols = tbl.column_names
        blob_col = next(c for c in cols if c.endswith("EncodedImage:blob"))
        ts = tbl.column("t").to_pylist(); blobs = tbl.column(blob_col).to_pylist()
        print(f"{len(ts)} frames")

        odom = {}
        try:
            ot = ds.filter_contents("world/odom").reader(index="t").to_arrow_table().to_pydict()
            tr = next((k for k in ot if k.endswith("Transform3D:translation")), None)
            qu = next((k for k in ot if k.endswith("Transform3D:quaternion")), None)
            if tr:
                for t_, tv, qv in zip(ot["t"], ot[tr], ot[qu]):
                    x, y = tv[0][0], tv[0][1]; qx, qy, qz, qw = qv[0]
                    odom[t_] = (x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        except Exception:
            pass
        odom_t = np.array([t_.total_seconds() if hasattr(t_, "total_seconds") else float(t_) for t_ in odom])
        odom_v = list(odom.values())
        print(f"odom samples: {len(odom_v)}")

        loc = ArucoLocalizer(a.tags); fuse = Localizer()
        for i, T in loc.tags.items():
            rr.log(f"replay/world/tags/{i}", rr.Transform3D(translation=T[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T[:3, :3]))), static=True)
            rr.log(f"replay/world/tags/{i}/marker", rr.Boxes3D(half_sizes=[[loc.sizes.get(i, loc.size) / 2] * 2 + [0.002]], labels=[f"tag {i}"]), static=True)
        n_det = n_fix = 0; ids = {}
        for k, (t_, blob) in enumerate(zip(ts, blobs)):
            if a.max and k >= a.max:
                break
            tsec = t_.total_seconds() if hasattr(t_, "total_seconds") else float(t_)
            bgr = cv2.imdecode(np.frombuffer(bytes(blob[0]) if isinstance(blob, list) else bytes(blob), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sight = loc.detect(rgb, intr)
            fix = loc.torso_in_world(sight)
            rr.set_time("t", duration=tsec)
            if sight:
                n_det += 1
                for s_ in sight:
                    ids[s_.id] = ids.get(s_.id, 0) + 1
                rr.log("obs/cam/rgb/aruco", rr.Boxes2D(mins=[s_.corners.min(0) for s_ in sight], sizes=[s_.corners.max(0) - s_.corners.min(0) for s_ in sight],
                                                       labels=[f"{s_.id} {s_.dist:.2f}m e{s_.reproj_err:.1f}" for s_ in sight], colors=[[255, 200, 0]]))
                for s_ in sight:
                    Tt = s_.T_opt_tag
                    rr.log(f"obs/cam/tags/{s_.id}", rr.Transform3D(translation=Tt[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(Tt[:3, :3]))))
                    rr.log(f"obs/cam/tags/{s_.id}/axes", rr.TransformAxes3D(0.1), static=True)
            else:
                rr.log("obs/cam/rgb/aruco", rr.Clear(recursive=False))
            if fix is not None:
                n_fix += 1
                rr.log("replay/world/fix", rr.Points3D([[fix[0], fix[1], 0.0]], radii=0.03, colors=[[255, 80, 80]]))
                rr.log("replay/world/fix_xy", rr.Scalars([fix[0], fix[1], math.degrees(fix[2])]))
                if len(odom_v):
                    o = odom_v[int(np.argmin(np.abs(odom_t - tsec)))]
                    fuse.update_odom(o)
                    fuse.update_fix(fix)
            if len(odom_v) and fuse.have_fix:
                o = odom_v[int(np.argmin(np.abs(odom_t - tsec)))]
                fuse.update_odom(o)
                x, y, yaw = fuse.pose()
                rr.log("replay/world/robot", rr.Transform3D(translation=[x, y, 0], rotation=rr.RotationAxisAngle(axis=[0, 0, 1], radians=yaw)))
            if k % 200 == 0:
                print(f"frame {k}/{len(ts)}  detections so far {n_det}  fixes {n_fix}")
        summary = {"frames": k + 1, "frames_with_tags": n_det, "fixes": n_fix, "tag_counts": ids, "rejected": fuse.n_rejected}
        rr.log("replay/summary", rr.TextDocument(json.dumps(summary, indent=2)), static=True)
        print(json.dumps(summary)); print(f"wrote {out}  ->  uv run rerun {src} {out}")
    finally:
        srv.terminate()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

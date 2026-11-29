"""Replay a live recording through the world model (g1/worldmodel.py), offline, to tune the slab fusion.

    uv run python scripts/replay_world.py logs/tags_walk_04.rrd            # -> logs/tags_walk_04_world.rrd
    uv run rerun logs/tags_walk_04_world.rrd

Uses what run_policy.py --slab --extcam logged:
  head      obs/cam/depth + obs/cam pinhole, robot pose world/robot (the live EKF), torso tilt from obs/imu/rpy +
            obs/joints/q/waist -> WorldModel.process(head=...) exactly like g1/robot.py submits it
  external  ext/depth (half-res 16-bit, rectified-left frame) placed with the logged camera pose world/box/ext_cam
            and the GM461 calibration (calib.json of a gmcam recording) -> box-frame points with stereo noise ->
            grid + variance grid -> WorldModel.process(ext=...)
Writes a self-contained recording (tray, robot, both images, clouds, raw fit vs filtered slab, stats/slab/*).
"""
import argparse
import glob
import json
import math
import os
import sys
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rerun as rr  # noqa: E402
import rerun.blueprint as rrb  # noqa: E402

from g1 import slabtrack as st  # noqa: E402
from g1.aruco import ArucoLocalizer  # noqa: E402
from g1.geometry import T, T_2d, T_TORSO_OPT, inv, quat_xyzw, rpy_to_R  # noqa: E402
from g1.worldmodel import WorldModel, stereo_depth_var, torso_tilt  # noqa: E402
from replay_fused import Interp, open_rrd, secs  # noqa: E402


def m3(v, shape):
    a = np.array(v, float)
    return a[: int(np.prod(shape))].reshape(shape)


def load_gm461_calib(path=None):
    if path is None:
        cands = sorted(glob.glob(os.path.expanduser("~/recordings/gm461/*/calib.json")))
        latest = os.path.expanduser("~/recordings/gm461/calib_latest.json")
        path = latest if os.path.exists(latest) else cands[-1]
    c = json.load(open(path))
    S = c["sources"]
    R_L = m3(S["Left"]["Rotation"]["values"], (3, 3))
    K2 = m3(S["Left"]["Intrinsic2"]["values"], (3, 3))
    T_left_rgb = np.array(c["derived"]["T_left_to_rgb"]); T_left_rgb[:3, 3] /= 1000.0
    return {"R_L": R_L, "K2": K2, "wh": (S["Left"]["IntrinsicWidth"], S["Left"]["IntrinsicHeight"]), "T_left_rgb": T_left_rgb,
            "B": c["derived"]["baseline_m"], "K_rgb": np.array(c["derived"]["K_rgb"]), "path": path}


def column(tb, suffix):
    return next((c for c in tb.column_names if c.endswith(suffix)), None)


def rows(ds, ent, index="wall"):
    try:
        return ds.filter_contents(ent).reader(index=index).to_arrow_table()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rrd")
    ap.add_argument("--out")
    ap.add_argument("--calib", help="GM461 calib.json (default: newest gmcam recording)")
    ap.add_argument("--head-every", type=int, default=1)
    ap.add_argument("--no-head", action="store_true"); ap.add_argument("--no-ext", action="store_true")
    ap.add_argument("--tags", default=str(HERE.parent / "config/tags_box.json"))
    ap.add_argument("--dump", nargs="*", type=float, default=[], metavar="SEC", help="save the height map (npz) at these seconds into the recording")
    ap.add_argument("--dump-dir", default=str(HERE.parent / "logs/.replay_walk03"))
    a = ap.parse_args()
    src = Path(a.rrd).resolve()
    out = Path(a.out) if a.out else src.with_name(src.stem + "_world.rrd")
    cal = load_gm461_calib(a.calib)
    print("GM461 calib:", cal["path"])

    ds, close = open_rrd(src)
    try:
        # ---------------------------------------------------------------- read the streams (wall time)
        pin = ds.filter_contents("obs/cam").reader(index=None).to_arrow_table().to_pydict()
        M = np.array(pin["/obs/cam:Pinhole:image_from_camera"][0][0]).reshape(3, 3).T
        intr = (float(M[0, 0]), float(M[1, 1]), float(M[0, 2]), float(M[1, 2]))

        def scal(ent):
            tb = rows(ds, ent)
            c = column(tb, "Scalars:scalars")
            t, v = [], []
            for w, x in zip(tb.column("wall").to_pylist(), tb.column(c).to_pylist()):
                if x is not None and w is not None:
                    t.append(w.timestamp()); v.append([float(y) for y in x])
            return Interp(np.array(t), np.array(v))
        imu, waist = scal("obs/imu/rpy"), scal("obs/joints/q/waist")

        tb = rows(ds, "world/robot")
        tr, qu = column(tb, "Transform3D:translation"), column(tb, "Transform3D:quaternion")
        rp = []
        for w, tv, qv in zip(tb.column("wall").to_pylist(), tb.column(tr).to_pylist(), tb.column(qu).to_pylist()):
            if w is None or tv is None or qv is None:
                continue
            qx, qy, qz, qw = qv[0]
            rp.append((w.timestamp(), tv[0][0], tv[0][1], math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))))
        rp = np.array(sorted(rp)); robot = Interp(rp[:, 0], rp[:, 1:], angle_cols=(2,))
        print(f"robot poses {len(rp)}  ({rp[-1,0]-rp[0,0]:.0f} s)")

        ev = []
        if not a.no_head:
            tb = rows(ds, "obs/cam/depth")
            bc, fc = column(tb, "DepthImage:buffer"), column(tb, "DepthImage:format")
            for k, (w, b, f) in enumerate(zip(tb.column("wall").to_pylist(), tb.column(bc), tb.column(fc))):
                if w is not None and b.is_valid and k % a.head_every == 0 and rp[0, 0] <= w.timestamp() <= rp[-1, 0]:
                    ev.append((w.timestamp(), "head", (b, f)))
            tb = rows(ds, "obs/cam/rgb")
            rc = column(tb, "EncodedImage:blob")
            for w, b in zip(tb.column("wall").to_pylist(), tb.column(rc)):
                if w is not None and b.is_valid:
                    ev.append((w.timestamp(), "head_rgb", b))
        if not a.no_ext:
            tb = rows(ds, "world/box/ext_cam")
            tr, qu = column(tb, "Transform3D:translation"), column(tb, "Transform3D:quaternion")
            cp = []
            if tr:
                for w, tv, qv in zip(tb.column("wall").to_pylist(), tb.column(tr).to_pylist(), tb.column(qu).to_pylist()):
                    if w is not None and tv is not None and qv is not None:
                        cp.append((w.timestamp(), np.array(tv[0]), np.array(qv[0])))
            print(f"external camera poses {len(cp)}")
            tb = rows(ds, "ext/depth")
            bc, fc = column(tb, "DepthImage:buffer"), column(tb, "DepthImage:format")
            for w, b, f in zip(tb.column("wall").to_pylist(), tb.column(bc), tb.column(fc)):
                if w is not None and b.is_valid:
                    ev.append((w.timestamp(), "ext", (b, f)))
            tb = rows(ds, "world/box/ext_cam/rgb")
            rc = column(tb, "EncodedImage:blob")
            for w, b in zip(tb.column("wall").to_pylist(), tb.column(rc)):
                if w is not None and b.is_valid:
                    ev.append((w.timestamp(), "ext_rgb", b))
        ev.sort(key=lambda e: e[0])
        print(f"events: {sum(e[1]=='head' for e in ev)} head depth, {sum(e[1]=='ext' for e in ev)} external depth")

        # ---------------------------------------------------------------- output recording
        rr.init("g1_world_replay", recording_id=f"world_{src.stem}")
        rr.save(str(out))
        rr.send_blueprint(rrb.Blueprint(rrb.Vertical(
            rrb.Horizontal(rrb.Spatial2DView(name="head rgb", origin="head/rgb"), rrb.Spatial2DView(name="external rgb", origin="world/box/ext_cam", contents=["world/box/ext_cam/rgb"]),
                           rrb.Spatial2DView(name="external depth", origin="ext/depth"),
                           rrb.Spatial2DView(name="fused height map", origin="slab/fused_heightmap"), rrb.Spatial2DView(name="height sigma (mm)", origin="slab/fused_sigma")),
            rrb.Horizontal(rrb.Spatial3DView(name="world (box frame)", origin="world"),
                           rrb.Vertical(rrb.TimeSeriesView(name="slab top: filtered / raw / external own (cm)", contents=["stats/slab/top_cm", "stats/slab/raw_top_cm", "stats/ext/slab_top_cm"]),
                                        rrb.TimeSeriesView(name="top sigma (cm)", contents=["stats/slab/top_sigma_cm"]),
                                        rrb.TimeSeriesView(name="offset (cm) / yaw", contents=["stats/slab/offset_cm", "stats/slab/yaw_deg"]),
                                        rrb.TimeSeriesView(name="sources (head, ext)", contents=["stats/slab/sources"]),
                                        rrb.TimeSeriesView(name="head frames: total / no rim / settling / mapped", contents=["stats/slab/head_frames"])),
                           column_shares=[3, 2]),
            row_shares=[1, 2]), collapse_panels=True))
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log("world/box/tray", rr.Boxes3D(centers=[[st.BOX_L / 2, st.BOX_W / 2, -st.BOX_H / 2]], half_sizes=[[st.BOX_L / 2, st.BOX_W / 2, st.BOX_H / 2]], colors=[[255, 180, 60]]), static=True)
        loc = ArucoLocalizer(a.tags)
        for i, Tw in loc.tags.items():
            rr.log(f"world/box/tags/{i}", rr.Transform3D(translation=Tw[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(Tw[:3, :3]))), static=True)
            rr.log(f"world/box/tags/{i}/sq", rr.Boxes3D(half_sizes=[[loc.sizes.get(i, loc.size) / 2] * 2 + [0.001]], labels=[str(i)], colors=[[20, 20, 20]]), static=True)

        wm = WorldModel(ext=None, log=True)
        dumps = sorted(a.dump); t_first = ev[0][0] if ev else 0.0
        last_jpeg = None
        n = 0
        for t, kind, payload in ev:
            rr.set_time("wall", timestamp=t)
            if kind == "head_rgb":
                rr.log("head/rgb", rr.EncodedImage(contents=bytes(payload.values[0].values.to_numpy(zero_copy_only=False)), media_type="image/jpeg"))
                continue
            if kind == "ext_rgb":
                last_jpeg = bytes(payload.values[0].values.to_numpy(zero_copy_only=False)); continue
            b, f = payload
            fm = f.values[0].as_py()
            depth = b.values[0].values.to_numpy(zero_copy_only=False).view("<u2").reshape(fm["height"], fm["width"])
            if kind == "head":
                x, y, yaw = robot(t)
                roll, pitch = torso_tilt(imu(t), np.concatenate([np.zeros(12), waist(t), np.zeros(14)]))
                rr.log("world/robot", rr.Transform3D(translation=[x, y, wm.z_torso], rotation=rr.RotationAxisAngle(axis=[0, 0, 1], radians=yaw)))
                rr.log("world/robot/axes", rr.TransformAxes3D(0.25))
                wm.process(t, head=(depth, intr, T_2d(x, y, yaw) @ T(rpy_to_R(roll, pitch, 0.0)) @ T_TORSO_OPT, t))
            else:
                k = int(np.argmin([abs(c[0] - t) for c in cp])) if cp else None
                msg = types.SimpleNamespace(t=t, T_box_cam=None, K_rgb=cal["K_rgb"], rgb_wh=(1280, 960), jpeg=last_jpeg, depth_png=None,
                                            cloud=None, slab=None, t_rx=t, proc_ms=0.0, grid=None, grid_var=None)
                last_jpeg = None
                rr.log("ext/depth", rr.DepthImage(depth, meter=1000.0, colormap="turbo"))
                if k is not None and abs(cp[k][0] - t) < 30.0:
                    tv, qv = cp[k][1], cp[k][2]
                    qx, qy, qz, qw = qv
                    Rq = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                                   [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                                   [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
                    T_box_cam = T(Rq, tv)
                    T_box_rect = T_box_cam @ cal["T_left_rgb"] @ T(cal["R_L"].T)
                    dh, dw = depth.shape
                    K2 = cal["K2"].copy(); K2[0] *= dw / cal["wh"][0]; K2[1] *= dh / cal["wh"][1]
                    Z = depth.astype(np.float32) / 1000.0
                    v, u = np.mgrid[0:dh, 0:dw]; m = (Z > 0.3) & (Z < 3.5)
                    Zm = Z[m]; P = np.stack([(u[m] - K2[0, 2]) / K2[0, 0] * Zm, (v[m] - K2[1, 2]) / K2[1, 1] * Zm, Zm], 1)
                    pts = (T_box_rect[:3, :3] @ P.T).T + T_box_rect[:3, 3]
                    lev = st.rim_level(pts)
                    if lev is not None:
                        pts[:, 2] -= lev(pts[:, 0], pts[:, 1])
                    keep = pts[:, 2] < 0.25
                    fmap = st.HeightMap(keep_s=1e9)
                    fmap.add(pts[keep], 0.0, var=stereo_depth_var(Zm[keep], K2[0, 0] * 2, cal["B"]))   # disparity noise at full res
                    live = fmap.live(0.0)
                    msg.T_box_cam, msg.grid, msg.grid_var = T_box_cam, np.where(live, fmap.z, np.nan), np.where(live, fmap.var, np.nan)
                    near = (np.abs(pts[:, 0] - 0.655) < 1.3) & (np.abs(pts[:, 1] - 0.31) < 1.0) & (pts[:, 2] > -0.9) & (pts[:, 2] < 0.8)
                    msg.cloud = pts[near][:: max(1, int(near.sum()) // 6000)]
                wm.process(t, ext=msg)
            n += 1
            while dumps and t - t_first >= dumps[0]:
                sec = dumps.pop(0); tag = "head" if a.no_ext else ("ext" if a.no_head else "both")
                np.savez(f"{a.dump_dir}/hmap_{tag}_{int(sec)}.npz", z=wm.hm.z, var=wm.hm.var, live=wm.hm.live(t), X=wm.hm.X, Y=wm.hm.Y,
                         slab=json.dumps(wm.slab(), default=float))
            if n % 200 == 0:
                s = wm.slab()
                print(f"{n} steps, head {wm.head_stats}, ext {wm.ext_stats}, slab " +
                      (f"top {s['top']*100:+.1f}±{s['sigma']['top']*100:.1f} cm src {s['sources']}" if s else "None"), flush=True)
        s = wm.slab()
        print("done. head", wm.head_stats, "ext", wm.ext_stats, "filter updates", wm.filter.n_upd, "rejected", wm.filter.n_rej)
        print(f"wrote {out}  ->  uv run rerun {out}")
    finally:
        close()


if __name__ == "__main__":
    main()

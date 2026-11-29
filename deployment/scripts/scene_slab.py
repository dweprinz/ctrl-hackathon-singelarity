"""Tray + slab tracking from the external GM461 stereo camera (gmcam recordings).

    uv run python scripts/scene_slab.py ~/recordings/gm461/2026-11-28_17-*_booth_* --out logs/scene_slab.rrd

Per clip (camera static within a clip):
  camera pose  ArUco on the RGB image (12-coeff distortion), ONE PnP over all corners of all tags seen,
               median over the clip's frames -> T_box_rgb; cross-checked with the tags in the rectified IR.
  depth        SGBM on the rectified IR pair (device Rotation + Intrinsic2, ~0.1 px row error, B = 66 mm).
  box frame    p_box = inv(T_rgb_box) @ T_left_to_rgb @ R_left^T @ p_rect   (gm461 calib.json)
  slab         same as scripts/replay_fused.py: rim levelling, 1 cm height map, known-size block fit
               (1.21 x 0.5175 x 0.116), per frame -> top vs rim, offset, yaw, tilt over time.
Needs the gmcam code for reading the rrd rows and the rectification maps: ~/Documents/hackathon/gm461/gmcam,
or set GMCAM_DIR. See scripts/README.md.
"""
import argparse
import csv
import json
import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import os  # noqa: E402
GMCAM_DIR = Path(os.environ.get("GMCAM_DIR", Path.home() / "Documents/hackathon/gm461/gmcam")).expanduser()
if not (GMCAM_DIR / "export.py").exists():
    sys.exit(f"gmcam code not found at {GMCAM_DIR}; set GMCAM_DIR=/path/to/gm461/gmcam")
sys.path.insert(0, str(GMCAM_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rerun as rr  # noqa: E402
import rerun.blueprint as rrb  # noqa: E402

import calib as gmcalib  # noqa: E402  (gmcam)
from export import iter_rows  # noqa: E402  (gmcam)
from rectify_check import device_maps  # noqa: E402  (gmcam)
from g1.aruco import ArucoLocalizer  # noqa: E402
from g1.boxfit import BOX_H, BOX_L, BOX_W  # noqa: E402
from g1.geometry import T, inv, quat_xyzw  # noqa: E402
from replay_fused import SLAB_T, HeightMap, fit_slab, log_slab, rim_level  # noqa: E402
from g1 import slab as slabmod  # noqa: E402


def tag_corners_world(loc, i):
    Tw = loc.tags[i]; o = loc.obj(i).astype(float)
    return (Tw[:3, :3] @ o.T).T + Tw[:3, 3]


def tags_pose(loc, gray, K, D):
    """-> (T_cam_box 4x4, ids, rms px) from one PnP over all tag corners, or None."""
    corners, ids, _ = loc.det.detectMarkers(gray)
    if ids is None:
        return None
    W, P, used = [], [], []
    for c, i in zip(corners, ids.flatten()):
        if int(i) in loc.tags:
            W.append(tag_corners_world(loc, int(i))); P.append(c.reshape(4, 2)); used.append(int(i))
    if len(used) < 2:
        return None
    W = np.concatenate(W); P = np.concatenate(P).astype(np.float64)
    ok, rv, tv = cv2.solvePnP(W, P, K, D, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rv, tv = cv2.solvePnPRefineLM(W, P, K, D, rv, tv)
    proj, _ = cv2.projectPoints(W, rv, tv, K, D)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - P) ** 2, 1))))
    Rm, _ = cv2.Rodrigues(rv)
    return T(Rm, tv.flatten()), used, rms


def pool_pose(loc, clips):
    """Static camera: median image position of every tag corner over all frames of all clips, then one PnP.
    Single tags per frame are fine here (occlusion by the batt / the person varies over time)."""
    obs = {}
    K = D = None
    for clip in clips:
        c = json.load(open(clip / "calib.json"))
        K = np.array(c["derived"]["K_rgb"]); D = gmcalib._m(c["sources"]["Texture"], "Distortion", (12,))
        for ent, f, dt, kind, payload in iter_rows(str(clip / "recording.rrd")):
            if ent != "/rgb":
                continue
            g = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
            corners, ids, _ = loc.det.detectMarkers(g)
            if ids is not None:
                for cc, i in zip(corners, ids.flatten()):
                    if int(i) in loc.tags:
                        obs.setdefault(int(i), []).append(cc.reshape(4, 2))
    W, P, used = [], [], {}
    for i, lst in obs.items():
        arr = np.array(lst)
        med = np.median(arr, 0)
        ok = np.max(np.linalg.norm(arr - med, axis=2), axis=1) < 3.0          # drop sightings off by > 3 px (partly covered)
        if ok.sum() < 3:
            continue
        W.append(tag_corners_world(loc, i)); P.append(np.median(arr[ok], 0)); used[i] = int(ok.sum())
    W = np.concatenate(W); P = np.concatenate(P).astype(np.float64)
    ok, rv, tv = cv2.solvePnP(W, P, K, D, flags=cv2.SOLVEPNP_SQPNP)
    rv, tv = cv2.solvePnPRefineLM(W, P, K, D, rv, tv)
    proj, _ = cv2.projectPoints(W, rv, tv, K, D)
    res = np.linalg.norm(proj.reshape(-1, 2) - P, axis=1)
    Rm, _ = cv2.Rodrigues(rv)
    Tcb = T(Rm, tv.flatten())
    per_tag = {i: round(float(np.mean(res[4 * k:4 * k + 4])), 2) for k, i in enumerate(used)}
    return Tcb, f"tags {used} (sightings), reproj px per tag {per_tag}, camera at {inv(Tcb)[:3, 3].round(3)} m in the box frame"


def median_pose(Ts):
    """Robust average of nearby 4x4 poses: median translation, rotation = SVD-projected mean."""
    t = np.median([M[:3, 3] for M in Ts], 0)
    U, _, Vt = np.linalg.svd(np.mean([M[:3, :3] for M in Ts], 0))
    R = U @ Vt
    return T(R, t)


def to8(img16):
    """10-bit IR -> 8-bit with a robust stretch."""
    lo, hi = np.percentile(img16, (1, 99.5))
    return np.clip((img16.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1)), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", help="gmcam recording folders")
    ap.add_argument("--tags", default=str(HERE.parent / "config/tags_box.json"))
    ap.add_argument("--out", default=str(HERE.parent / "logs/scene_slab.rrd"))
    ap.add_argument("--every", type=int, default=1, help="use every Nth frame")
    a = ap.parse_args()
    loc = ArucoLocalizer(a.tags)

    rr.init("g1_scene_slab", recording_id="scene_slab")
    rr.save(a.out)
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(
        rrb.Spatial3DView(origin="world", name="tray (box frame)"),
        rrb.Vertical(rrb.Spatial2DView(origin="world/cam/rgb_cam", name="external RGB"),
                     rrb.Spatial2DView(origin="slab/heightmap", name="slab height map"),
                     rrb.TimeSeriesView(origin="stats/slab", name="slab")), column_shares=[3, 2]), collapse_panels=True))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("world/tray/outer", rr.Boxes3D(centers=[[BOX_L / 2, BOX_W / 2, -BOX_H / 2]], half_sizes=[[BOX_L / 2, BOX_W / 2, BOX_H / 2]], colors=[[255, 180, 60]]), static=True)
    rr.log("world/tray/cavity", rr.Boxes3D(centers=[[BOX_L / 2, BOX_W / 2, -SLAB_T / 2]], half_sizes=[[slabmod.CAV_L / 2, slabmod.CAV_W / 2, SLAB_T / 2]], colors=[[160, 120, 60]]), static=True)
    for i, Tw in loc.tags.items():
        rr.log(f"world/tray/tags/{i}", rr.Transform3D(translation=Tw[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(Tw[:3, :3]))), static=True)
        rr.log(f"world/tray/tags/{i}/sq", rr.Boxes3D(half_sizes=[[loc.sizes.get(i, loc.size) / 2] * 2 + [0.001]], labels=[str(i)], colors=[[20, 20, 20]]), static=True)

    shared_pose = [pool_pose(loc, [Path(c_).expanduser() for c_ in a.clips])]
    summary = []
    for clip in a.clips:
        clip = Path(clip).expanduser()
        c = json.load(open(clip / "calib.json"))
        S = c["sources"]
        K_rgb = np.array(c["derived"]["K_rgb"]); D_rgb = gmcalib._m(S["Texture"], "Distortion", (12,))
        R_L = gmcalib._m(S["Left"], "Rotation", (3, 3))
        T_left_rgb = np.array(c["derived"]["T_left_to_rgb"]); T_left_rgb[:3, 3] /= 1000.0      # p_rgb = T @ p_left (m)
        rows = {}
        for ent, f, dt, kind, payload in iter_rows(str(clip / "recording.rrd")):
            rows.setdefault(f, {"dt": dt})[ent] = payload
        frames = sorted(k for k, v in rows.items() if {"/left", "/right", "/rgb"} <= set(v))[::a.every]
        times = {int(r["device_timestamp_us"]): float(r["host_unix_time"]) for r in csv.DictReader(open(clip / "frames.csv"))}
        print(f"{clip.name}: {len(frames)} frames", flush=True)
        if not frames:
            continue
        h, w = rows[frames[0]]["/left"].shape
        maps = device_maps(c, w, h)
        K2 = maps["K2_Left"]; fx, cx, cy = K2[0, 0], K2[0, 2], K2[1, 2]
        B = c["derived"]["baseline_m"]
        T_rgb_box, info = shared_pose[0]
        T_box_rect = inv(T_rgb_box) @ T_left_rgb @ T(R_L.T)                 # rectified-left points -> box
        print(f"  camera pose (shared over clips): {info}", flush=True)
        rr.log("world/cam", rr.Transform3D(translation=T_box_rect[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T_box_rect[:3, :3]))))
        T_box_rgb = inv(T_rgb_box)
        rr.log("world/cam/rgb_cam", rr.Transform3D(mat3x3=(inv(T_box_rect) @ T_box_rgb)[:3, :3], translation=(inv(T_box_rect) @ T_box_rgb)[:3, 3]))
        rr.log("world/cam/rgb_cam", rr.Pinhole(image_from_camera=K_rgb, resolution=[1280, 960], image_plane_distance=0.3))
        # ---- stereo -> box-frame points -> per-frame slab fit
        sgbm = cv2.StereoSGBM_create(minDisparity=16, numDisparities=128, blockSize=5, P1=8 * 25, P2=32 * 25,
                                     uniquenessRatio=8, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        prior = None
        for f in frames:
            t = times.get(int(rows[f]["dt"] / 1000) if rows[f]["dt"] else -1, None)
            rr.set_time("wall", timestamp=t) if t else rr.set_time("frame", sequence=f)
            L = cv2.remap(to8(rows[f]["/left"]), *maps["Left"], cv2.INTER_LINEAR)
            R = cv2.remap(to8(rows[f]["/right"]), *maps["Right"], cv2.INTER_LINEAR)
            disp = sgbm.compute(L, R).astype(np.float32) / 16.0
            v, u = np.mgrid[0:h:2, 0:w:2]; dd = disp[::2, ::2]
            m = dd > 20
            Z = fx * B / dd[m]
            P = np.stack([(u[m] - cx) / fx * Z, (v[m] - cy) / fx * Z, Z], 1)
            P = P[(Z > 0.3) & (Z < 3.5)]
            pts = (T_box_rect[:3, :3] @ P.T).T + T_box_rect[:3, 3]
            rr.log("world/cam/rgb_cam", rr.EncodedImage(contents=rows[f]["/rgb"], media_type="image/jpeg"))
            near = (pts[:, 0] > -0.6) & (pts[:, 0] < BOX_L + 0.6) & (pts[:, 1] > -0.6) & (pts[:, 1] < BOX_W + 0.6) & (pts[:, 2] > -0.9) & (pts[:, 2] < 0.8)
            q = pts[near][::2]
            zc = np.clip((q[:, 2] + 0.15) / 0.3, 0, 1)
            rr.log("world/stereo", rr.Points3D(q, radii=0.003, colors=np.stack([255 * zc, 200 * (1 - np.abs(zc - 0.5) * 2), 255 * (1 - zc)], 1).astype(np.uint8)))
            corr = rim_level(pts)
            if corr is not None:
                pts = pts.copy(); pts[:, 2] -= corr(pts[:, 0], pts[:, 1])
            hm = HeightMap(keep_s=0.5, alpha=1.0)
            hm.add(pts[(pts[:, 2] < 0.25)], 0.0)                 # arms/torso above 25 cm are not the slab
            fit = fit_slab(hm, 0.0, prior)
            log_slab(hm, 0.0, fit)
            rr.log("stats/slab/rim_levelled", rr.Scalars([1.0 if corr is not None else 0.0]))
            if fit and "cx" in fit:
                prior = fit
                summary.append((clip.name, f, fit["top"], fit["dx"], fit["dy"], math.degrees(fit["yaw"]), fit["covered"]))
        if summary:
            s = np.array([r[2:] for r in summary if r[0] == clip.name], float)
            if len(s):
                print(f"  slab: top {np.median(s[:,0])*100:+.1f} cm (first {s[0,0]*100:+.1f}, last {s[-1,0]*100:+.1f}), "
                      f"offset {np.median(s[:,1])*100:+.1f}/{np.median(s[:,2])*100:+.1f} cm, yaw {np.median(s[:,3]):+.1f} deg, coverage {np.median(s[:,4]):.2f}", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

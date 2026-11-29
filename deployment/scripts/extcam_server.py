"""External GM461 stereo camera -> tray/slab observations for the live world model.

    # live camera (owns the GM461; gmcam daemon must NOT be running)
    uv run python scripts/extcam_server.py --port 5700
    # replay recorded gmcam clips instead of the camera (same output, for testing without hardware)
    uv run python scripts/extcam_server.py --from-rrd ~/recordings/gm461/2026-11-28_17-1*_booth_*
    # look at it on its own: add --spawn (or --connect 127.0.0.1:9877)

Pipeline (own process, so the robot's 50 Hz loop never waits on it):
  capture thread   tysdk fetch loop (live) or clip replay at the recorded pace; keeps only the latest frame.
                   Live: on-camera depth (640x400 mm, registered to the rectified left IR) + RGB JPEG;
                   --stereo instead streams the IR pair and computes SGBM depth on the laptop.
  pose             ArUco in the RGB image; the camera is static, so tag corners are pooled over a sliding window
                   (median per tag) and solved in one PnP; re-solved every few s, the pool is reset when new
                   sightings stop fitting (camera moved).
  slab             depth -> box frame -> rim levelling -> 1 cm height map (short memory) -> known-size block fit.
  output           TCP, latest message only, to any number of clients (g1/extcam.py):
                     b"EXT1" u32 len, JSON header | u32 len, zlib float16 height grid | u32 len, float16 Nx3 cloud
                     | u32 len, RGB JPEG | u32 len, 16-bit PNG depth preview in mm, half res (both empty when throttled)
Needs the gmcam code (tysdk.py, calib.py, export.py, rectify_check.py): ~/Documents/hackathon/gm461/gmcam or GMCAM_DIR.
"""
import argparse
import csv
import json
import math
import os
import socket
import struct
import sys
import threading
import time
import warnings
import zlib
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
GMCAM_DIR = Path(os.environ.get("GMCAM_DIR", Path.home() / "Documents/hackathon/gm461/gmcam")).expanduser()
if not (GMCAM_DIR / "tysdk.py").exists():
    sys.exit(f"gmcam code not found at {GMCAM_DIR}; set GMCAM_DIR=/path/to/gm461/gmcam")
sys.path.insert(0, str(GMCAM_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import calib as gmcalib  # noqa: E402  (gmcam)
from rectify_check import device_maps  # noqa: E402  (gmcam)
from g1.aruco import ArucoLocalizer  # noqa: E402
from g1.geometry import T, inv  # noqa: E402
from g1.slabtrack import HeightMap, fit_slab, frame_map, slab_to_dict  # noqa: E402

MAGIC = b"EXT1"
SERIAL = "207000165684"


# ------------------------------------------------------------------------------------------------ sources
class Frame:
    __slots__ = ("t", "rgb", "depth", "left", "right", "seq")

    def __init__(self, t, rgb=None, depth=None, left=None, right=None, seq=0):
        self.t, self.rgb, self.depth, self.left, self.right, self.seq = t, rgb, depth, left, right, seq


class Latest:
    """Single-slot mailbox: producer overwrites, consumer takes the newest (never blocks the producer)."""

    def __init__(self):
        self._v, self._seq, self._cv = None, 0, threading.Condition()

    def put(self, v):
        with self._cv:
            self._v = v; self._seq += 1; self._cv.notify_all()

    def get(self, after_seq, timeout=1.0):
        with self._cv:
            self._cv.wait_for(lambda: self._seq > after_seq, timeout=timeout)
            return (self._v, self._seq) if self._seq > after_seq else (None, after_seq)


class LiveGM461(threading.Thread):
    """Owns the camera. Depth + RGB (or IR pair + RGB with stereo=True). Reconnects without re-initialising the SDK
    (gmcam's reconnect calls _TYInitLib again, which fails with -1001 forever)."""

    def __init__(self, out: Latest, fps=10.0, stereo=False, rgb_target=30):
        super().__init__(daemon=True)
        import tysdk as T
        self.T, self.out, self.fps, self.stereo, self.rgb_target = T, out, fps, stereo, rgb_target
        self.calib, self.dev, self.stop_ev = None, None, threading.Event()
        self.n, self.drops, self.last_frame, self.n_none = 0, 0, time.time(), 0
        T.init()                                   # once per process
        self._open()

    def _open(self):
        T = self.T
        t0 = time.time()
        while True:
            try:
                self.dev = d = T.Device(serial=SERIAL); break
            except RuntimeError as e:
                if time.time() - t0 > 60 or self.stop_ev.is_set():
                    raise
                print("waiting for GM461:", str(e)[:100], flush=True); time.sleep(3)
        comps = [("Texture", 1), ("Left", 1), ("Right", 1)] if self.stereo else [("Texture", 1), ("Depth", 2)]
        for src in ("Left", "Right", "Depth", "Texture"):
            d.set_enum("SourceSelector", src); d.set_bool("ComponentEnable", False)
        for src, b in comps:
            d.set_enum("SourceSelector", src)
            d.set_bool("ComponentEnable", True)
            d.set_enum("BinningHorizontal", f"BinningHorizontal{b}"); d.set_enum("BinningVertical", f"BinningVertical{b}")
            d.set_bool("AcquisitionFrameRateEnable", True); d.set_float("AcquisitionFrameRate", self.fps)
        d.set_enum("LightControllerSelector", "LightController0"); d.set_bool("LightEnable", True); d.set_int("LightBrightness", 100)
        d.set_enum("SourceSelector", "Texture"); d.set_bool("ExposureAuto", True); d.set_int("ExposureTargetBrightness", self.rgb_target)
        self.calib = gmcalib.read_calib(d)          # volatile reads only, nothing is saved on the camera
        d.start(nbuf=4)
        print(f"GM461 open ({'IR pair + SGBM' if self.stereo else 'on-camera depth'} + RGB, {self.fps} fps requested)", flush=True)

    def _reconnect(self):
        try:
            self.dev.stop(); self.dev.close()
        except Exception:
            pass
        while not self.stop_ev.is_set():
            try:
                self._open(); return
            except Exception as e:
                print("GM461 reconnect failed:", str(e)[:120], flush=True); time.sleep(3)

    def run(self):
        T = self.T
        self.last_frame = time.time()
        names = {T.TY_COMPONENT_IR_CAM_LEFT: "left", T.TY_COMPONENT_IR_CAM_RIGHT: "right", T.TY_COMPONENT_RGB_CAM: "rgb", T.TY_COMPONENT_DEPTH_CAM: "depth"}
        last_id = None
        while not self.stop_ev.is_set():
            try:
                if getattr(self.dev, "offline", False):
                    raise RuntimeError("device reported offline")
                if time.time() - self.last_frame > 6.0:
                    raise RuntimeError(f"no frames for 6 s ({self.n} frames so far, {self.n_none} empty fetches)")
                f = self.dev.fetch(1000)
            except Exception as e:
                print("GM461 error:", str(e)[:120], "-> reconnect", flush=True)
                self._reconnect(); self.last_frame = time.time(); last_id = None; continue
            if f is None:
                self.n_none += 1
                continue
            now = time.time(); self.last_frame = now
            data = {}
            ref = None
            for k in range(f.validCount):
                im = f.image[k]; nm = names.get(im.componentID)
                if nm is None or im.status != 0:
                    continue
                ref = ref or im
                if nm in ("left", "right"):
                    raw, w, h, stride = T.decode_mono16(im)
                    data[nm] = np.frombuffer(raw, np.uint16).reshape(h, stride // 2)[:, :w].copy()
                elif nm == "rgb":
                    data["rgb"] = T.image_bytes(im)
                else:
                    data["depth"] = np.frombuffer(T.image_bytes(im), np.uint16).reshape(im.height, im.width).copy()
            self.dev.requeue(f)
            if ref is not None:
                if last_id is not None and ref.imageIndex > last_id + 1:
                    self.drops += ref.imageIndex - last_id - 1
                last_id = ref.imageIndex
            self.n += 1
            self.out.put(Frame(now, data.get("rgb"), data.get("depth"), data.get("left"), data.get("right"), self.n))

    def stop(self):
        self.stop_ev.set()
        try:
            self.dev.stop(); self.dev.close()
        except Exception:
            pass


class RrdReplay(threading.Thread):
    """Recorded gmcam clips -> frames at the recorded pace (host time rebased to now). IR pair + RGB (no depth)."""

    def __init__(self, out: Latest, clips, loop=False, speed=1.0):
        super().__init__(daemon=True)
        from export import iter_rows  # gmcam
        self.iter_rows, self.out, self.clips, self.loop, self.speed = iter_rows, out, [Path(c).expanduser() for c in clips], loop, speed
        self.calib = json.load(open(self.clips[0] / "calib.json"))
        self.stop_ev, self.n, self.drops, self.done = threading.Event(), 0, 0, False

    def run(self):
        while not self.stop_ev.is_set():
            for clip in self.clips:
                rows = {}
                for ent, f, dt, kind, payload in self.iter_rows(str(clip / "recording.rrd")):
                    rows.setdefault(f, {"dt": dt})[ent] = payload
                times = {int(r["device_timestamp_us"]): float(r["host_unix_time"]) for r in csv.DictReader(open(clip / "frames.csv"))}
                frames = sorted(k for k, v in rows.items() if {"/left", "/right", "/rgb"} <= set(v))
                print(f"replay {clip.name}: {len(frames)} frames", flush=True)
                t_rec0 = t_wall0 = None
                for f in frames:
                    if self.stop_ev.is_set():
                        return
                    tr = times.get(int(rows[f]["dt"] / 1000)) if rows[f]["dt"] else None
                    if tr is not None:
                        if t_rec0 is None:
                            t_rec0, t_wall0 = tr, time.time()
                        time.sleep(max(0.0, t_wall0 + (tr - t_rec0) / self.speed - time.time()))
                    self.n += 1
                    self.out.put(Frame(time.time(), rows[f]["/rgb"], None, rows[f]["/left"], rows[f]["/right"], self.n))
            if not self.loop:
                self.done = True; return

    def stop(self):
        self.stop_ev.set()


# ------------------------------------------------------------------------------------------------ geometry
def tag_corners_world(loc, i):
    Tw = loc.tags[i]; o = loc.obj(i).astype(float)
    return (Tw[:3, :3] @ o.T).T + Tw[:3, 3]


class PoseTracker:
    """Static camera pose from pooled tag sightings (median corners per tag over a sliding window)."""

    def __init__(self, loc, K, D, window=150, resolve_s=3.0, moved_px=12.0, moved_n=15):
        self.loc, self.K, self.D = loc, K, D
        self.obs = {}                       # id -> list of (4,2)
        self.window, self.resolve_s, self.moved_px = window, resolve_s, moved_px
        self.T_cam_box, self.info, self.t_solve, self.bad, self.moved_n = None, "", 0.0, 0, moved_n

    def add(self, gray, t):
        corners, ids, _ = self.loc.det.detectMarkers(gray)
        seen = []
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                i = int(i)
                if i in self.loc.tags:
                    self.obs.setdefault(i, []).append(c.reshape(4, 2)); self.obs[i] = self.obs[i][-self.window:]; seen.append((i, c.reshape(4, 2)))
        if self.T_cam_box is not None and seen:            # do the new sightings still fit? (camera bumped / moved)
            rv, _ = cv2.Rodrigues(self.T_cam_box[:3, :3]); tv = self.T_cam_box[:3, 3]
            errs = [np.mean(np.linalg.norm(cv2.projectPoints(tag_corners_world(self.loc, i), rv, tv, self.K, self.D)[0].reshape(-1, 2) - p, axis=1)) for i, p in seen]
            self.bad = self.bad + 1 if min(errs) > self.moved_px else 0
            if self.bad >= self.moved_n:
                print("extcam: tags no longer fit the camera pose -> camera moved, re-pooling", flush=True)
                self.obs = {i: [p] for i, p in seen}; self.T_cam_box = None; self.bad = 0
        if t - self.t_solve > self.resolve_s or self.T_cam_box is None:
            self._solve(t)
        return seen

    def _solve(self, t):
        W, P, used = [], [], {}
        for i, lst in self.obs.items():
            arr = np.array(lst); med = np.median(arr, 0)
            ok = np.max(np.linalg.norm(arr - med, axis=2), axis=1) < 3.0
            if ok.sum() >= 3:
                W.append(tag_corners_world(self.loc, i)); P.append(np.median(arr[ok], 0)); used[i] = int(ok.sum())
        if len(used) < 2:
            return
        W = np.concatenate(W); P = np.concatenate(P).astype(np.float64)
        ok, rv, tv = cv2.solvePnP(W, P, self.K, self.D, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return
        rv, tv = cv2.solvePnPRefineLM(W, P, self.K, self.D, rv, tv)
        res = np.linalg.norm(cv2.projectPoints(W, rv, tv, self.K, self.D)[0].reshape(-1, 2) - P, axis=1)
        if res.mean() > 4.0:
            return
        Rm, _ = cv2.Rodrigues(rv)
        self.T_cam_box = T(Rm, tv.flatten()); self.t_solve = t
        self.info = f"tags {sorted(used)} reproj {res.mean():.2f} px cam {inv(self.T_cam_box)[:3, 3].round(3).tolist()}"


def to8(img16):
    lo, hi = np.percentile(img16[::4, ::4], (1, 99.5))
    return np.clip((img16.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1)), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ server
class Publisher(threading.Thread):
    """TCP server: every client gets the newest message (old ones are dropped, never queued)."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.srv = socket.socket(); self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("0.0.0.0", port)); self.srv.listen(4)
        self.box = Latest(); self.port = port

    def run(self):
        while True:
            c, addr = self.srv.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print("extcam client", addr, flush=True)
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        seq = 0
        try:
            while True:
                msg, seq = self.box.get(seq, timeout=2.0)
                if msg is not None:
                    c.sendall(msg)
        except OSError:
            pass
        finally:
            c.close()


def pack(header, grid, cloud, jpeg, depth_png=None):
    h = json.dumps(header).encode()
    g = zlib.compress(np.nan_to_num(grid, nan=np.float16(np.nan)).astype(np.float16).tobytes(), 1) if grid is not None else b""
    cl = cloud.astype(np.float16).tobytes() if cloud is not None else b""
    j = jpeg or b""
    dp = depth_png or b""
    return b"".join([MAGIC, struct.pack("<I", len(h)), h, struct.pack("<I", len(g)), g, struct.pack("<I", len(cl)), cl, struct.pack("<I", len(j)), j,
                     struct.pack("<I", len(dp)), dp])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5700)
    ap.add_argument("--from-rrd", nargs="+", help="replay gmcam clip folders instead of the live camera")
    ap.add_argument("--loop", action="store_true", help="loop the replay")
    ap.add_argument("--stereo", action="store_true", help="live: stream the IR pair and run SGBM here instead of on-camera depth")
    ap.add_argument("--fps", type=float, default=10.0, help="live camera frame rate request")
    ap.add_argument("--rate", type=float, default=5.0, help="max processing / publish rate (Hz)")
    ap.add_argument("--jpeg-hz", type=float, default=2.0, help="how often the RGB frame is sent along")
    ap.add_argument("--latency", type=float, default=0.15, help="s from exposure to host receive (device clock not synced)")
    ap.add_argument("--tags", default=str(HERE.parent / "config/tags_box.json"))
    ap.add_argument("--spawn", action="store_true"); ap.add_argument("--connect")
    ap.add_argument("--snapshot", metavar="DIR", help="save the latest RGB + depth images here every 10 s (debugging)")
    a = ap.parse_args()

    frames = Latest()
    src = RrdReplay(frames, a.from_rrd, loop=a.loop) if a.from_rrd else LiveGM461(frames, fps=a.fps, stereo=a.stereo)
    c = src.calib
    S = c["sources"]
    K_rgb = np.array(c["derived"]["K_rgb"]); D_rgb = gmcalib._m(S["Texture"], "Distortion", (12,))
    R_L = gmcalib._m(S["Left"], "Rotation", (3, 3))
    T_left_rgb = np.array(c["derived"]["T_left_to_rgb"]); T_left_rgb[:3, 3] /= 1000.0
    B = c["derived"]["baseline_m"]
    loc = ArucoLocalizer(a.tags)
    pose = PoseTracker(loc, K_rgb, D_rgb)
    pub = Publisher(a.port); pub.start()
    print(f"extcam server on :{a.port}", flush=True)
    rr = None
    if a.spawn or a.connect:
        import rerun as rr
        rr.init("g1_extcam")
        if a.spawn:
            rr.spawn()
        else:
            rr.connect_grpc(a.connect if "://" in a.connect else f"rerun+http://{a.connect}/proxy")
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    src.start()

    maps, sgbm = {}, None
    hm = HeightMap(keep_s=1.5, alpha=0.6)
    prior, seq, last_jpeg, n_out, t_rate, t_stat = None, 0, 0.0, 0, 0.0, time.time()
    proc_ms = []
    t_dbg = t_snap = 0.0
    while True:
        if time.time() - t_dbg > 5.0:
            t_dbg = time.time()
            if pose.T_cam_box is None:
                print(f"extcam: frames {src.n} (empty fetches {getattr(src, 'n_none', 0)}, drops {src.drops}), no camera pose yet: "
                      f"tag sightings {dict((i, len(v)) for i, v in pose.obs.items())} (need >= 3 each on >= 2 tags)", flush=True)
        fr, seq = frames.get(seq, timeout=2.0)
        if a.snapshot and fr is not None and time.time() - t_snap > 10.0:
            t_snap = time.time()
            Path(a.snapshot).mkdir(parents=True, exist_ok=True)
            if fr.rgb:
                open(Path(a.snapshot) / "ext_rgb.jpg", "wb").write(fr.rgb)
            if fr.depth is not None:
                cv2.imwrite(str(Path(a.snapshot) / "ext_depth.png"), cv2.applyColorMap(cv2.convertScaleAbs(fr.depth, alpha=255.0 / 3000), cv2.COLORMAP_TURBO))
            print(f"extcam: snapshot -> {a.snapshot} (rgb {len(fr.rgb) if fr.rgb else 0} B, depth {None if fr.depth is None else fr.depth.shape}"
                  f"{'' if fr.depth is None else f', median {np.median(fr.depth[fr.depth > 0]) if (fr.depth > 0).any() else 0:.0f} mm, valid {(fr.depth > 0).mean():.0%}'})", flush=True)
        if fr is None:
            if getattr(src, "done", False):
                print("replay finished"); break
            continue
        if fr.t - t_rate < 1.0 / a.rate:
            continue
        t_rate = fr.t
        t0 = time.time()
        t_obs = fr.t - a.latency
        gray = cv2.imdecode(np.frombuffer(fr.rgb, np.uint8), cv2.IMREAD_GRAYSCALE) if fr.rgb else None
        if gray is not None:
            pose.add(gray, t_obs)
        if pose.T_cam_box is None:
            # no tags yet: still stream the images so the camera can be aimed / watched; no grid, no slab
            if fr.rgb and fr.t - last_jpeg > 1.0 / a.jpeg_hz:
                last_jpeg = fr.t
                dp = None
                if fr.depth is not None:
                    dp = cv2.imencode(".png", (fr.depth[::2, ::2].astype(np.float32) * float(c.get("DepthScaleUnit") or 1.0)).astype(np.uint16))[1].tobytes()
                header = {"t": t_obs, "seq": fr.seq, "T_box_cam": None, "T_box_rect": None, "K_rgb": K_rgb.tolist(), "rgb_wh": [1280, 960],
                          "levelled": False, "slab": None, "grid": {"shape": [0, 0]}, "proc_ms": 0.0, "pose_info": "no camera pose (no tags in view)"}
                pub.box.put(pack(header, None, None, fr.rgb, dp))
            continue
        T_box_rect = inv(pose.T_cam_box) @ T_left_rgb @ T(R_L.T)
        # depth (rectified-left frame) -> points
        if fr.depth is not None:
            dh, dw = fr.depth.shape
            if (dw, dh) not in maps:
                K2 = gmcalib._m(S["Left"], "Intrinsic2", (3, 3)).copy(); K2[0] *= dw / S["Left"]["IntrinsicWidth"]; K2[1] *= dh / S["Left"]["IntrinsicHeight"]
                maps[(dw, dh)] = K2
            K2 = maps[(dw, dh)]
            z = fr.depth[::1, ::1].astype(np.float32) / 1000.0 * float(c.get("DepthScaleUnit") or 1.0)
            depth_mm = (z[::2, ::2] * 1000.0).astype(np.uint16)
            v, u = np.mgrid[0:dh, 0:dw]; m = (z > 0.3) & (z < 3.5)
            Z = z[m]; P = np.stack([(u[m] - K2[0, 2]) / K2[0, 0] * Z, (v[m] - K2[1, 2]) / K2[1, 1] * Z, Z], 1)
        elif fr.left is not None:
            h, w = fr.left.shape
            if (w, h) not in maps:
                maps[(w, h)] = device_maps(c, w, h)
                sgbm = cv2.StereoSGBM_create(minDisparity=16, numDisparities=128, blockSize=5, P1=8 * 25, P2=32 * 25, uniquenessRatio=8,
                                             speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
            dm = maps[(w, h)]; K2 = dm["K2_Left"]
            L = cv2.remap(to8(fr.left), *dm["Left"], cv2.INTER_LINEAR); R = cv2.remap(to8(fr.right), *dm["Right"], cv2.INTER_LINEAR)
            disp = sgbm.compute(L, R).astype(np.float32) / 16.0
            dq = disp[::2, ::2]
            depth_mm = np.where(dq > 20, K2[0, 0] * B / np.maximum(dq, 1e-3) * 1000.0, 0).clip(0, 65535).astype(np.uint16)
            v, u = np.mgrid[0:h:2, 0:w:2]; dd = disp[::2, ::2]; m = dd > 20
            Z = K2[0, 0] * B / dd[m]; P = np.stack([(u[m] - K2[0, 2]) / K2[0, 0] * Z, (v[m] - K2[1, 2]) / K2[0, 0] * Z, Z], 1)
            P = P[(Z > 0.3) & (Z < 3.5)]
        else:
            continue
        pts = (T_box_rect[:3, :3] @ P.T).T + T_box_rect[:3, 3]
        fm, levelled = frame_map(pts)
        hm.merge(np.where(fm.live(0.0), fm.z, np.nan), t_obs)
        fit = fit_slab(hm, t_obs, prior)
        if fit and "cx" in fit:
            prior = fit
        near = (np.abs(pts[:, 0] - 0.655) < 1.3) & (np.abs(pts[:, 1] - 0.31) < 1.0) & (pts[:, 2] > -0.9) & (pts[:, 2] < 0.8)
        cloud = pts[near]
        cloud = cloud[:: max(1, len(cloud) // 6000)]
        jpeg = fr.rgb if fr.rgb and fr.t - last_jpeg > 1.0 / a.jpeg_hz else None
        depth_png = cv2.imencode(".png", depth_mm)[1].tobytes() if jpeg else None
        if jpeg:
            last_jpeg = fr.t
        dt_ms = (time.time() - t0) * 1000; proc_ms.append(dt_ms)
        header = {"t": t_obs, "seq": fr.seq, "T_box_cam": inv(pose.T_cam_box).tolist(), "T_box_rect": T_box_rect.tolist(),
                  "K_rgb": K_rgb.tolist(), "rgb_wh": [1280, 960], "levelled": levelled, "slab": slab_to_dict(fit),
                  "grid": {"shape": list(hm.z.shape)}, "proc_ms": round(dt_ms, 1), "pose_info": pose.info}
        pub.box.put(pack(header, hm.snapshot(t_obs), cloud, jpeg, depth_png))
        n_out += 1
        if rr is not None:
            rr.set_time("wall", timestamp=t_obs)
            rr.log("world/ext/cloud", rr.Points3D(cloud, radii=0.004))
            if fit and "cx" in fit:
                rr.log("world/ext/slab", rr.Boxes3D(centers=[[fit["cx"], fit["cy"], fit["top"] - 0.058]], half_sizes=[[0.605, 0.25875, 0.058]],
                                                    rotations=[rr.RotationAxisAngle(axis=[0, 0, 1], radians=fit["yaw"])], colors=[[255, 230, 80]],
                                                    labels=[f"top {fit['top']*100:+.1f} cm"]))
        if time.time() - t_stat > 5.0:
            print(f"extcam: {n_out / (time.time() - t_stat):.1f} msg/s, proc {np.median(proc_ms):.0f} ms, frames {src.n} drops {src.drops}, "
                  f"{pose.info}, slab top {fit['top']*100:+.1f} cm" if fit and "cx" in fit else f"extcam: {n_out} msgs, proc {np.median(proc_ms):.0f} ms, {pose.info}", flush=True)
            n_out, t_stat, proc_ms = 0, time.time(), []


if __name__ == "__main__":
    main()

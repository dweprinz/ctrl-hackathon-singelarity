"""World model for the tray + slab: one box-frame height map fed by every depth source, one slab fit, one filter.

Live, in its own thread (~3 Hz) so the 50 Hz control loop only hands over data and reads results:
    wm = WorldModel(ext=ExtCamClient(...), log=True); wm.start()
    wm.submit_head(depth_mm, intr, T_box_opt, t)     # head camera frame + its pose in the box frame (cheap, non-blocking)
    wm.slab()                                         # newest filtered slab estimate (dict, with sigma) or None
Offline (scripts/replay_world.py): the same step, driven by recorded time:
    wm.process(now, ext=msg_or_None, head=(depth, intr, T_box_opt, t) or None)

Fusion:
  height map  g1/slabtrack.HeightMap in Kalman mode: every cell keeps a height + variance; each source's points carry
              their depth noise (head D435 ~5 mm at 1 m, GM461 ~1.5 cm at 1.5 m) plus a pose term, so the more precise
              view of a cell wins and stale cells fade (variance grows with time).
  slab        fit_slab on the merged map (known-size block, tray-wall constraint) -> measurement for SlabFilter, a
              6-state Kalman filter (position, yaw, top height, tilt) with a chi-square gate. obs.slab is the filter
              state + 1-sigma, plus the raw fit and which sources fed it.
Sources:
  head camera  depth placed with the fused robot pose and torso tilt; rim levelling per frame removes most height /
               tilt error (frames without rim in view are dropped); the torso height above the rim is learned from it.
  external     GM461 (scripts/extcam_server.py): grids already in the box frame (+ variance grid when sent), or raw
               depth + camera pose (replay), turned into points here.
"""
import math
import threading
import time

import numpy as np

from . import slabtrack as st
from .slab import backproject

TORSO_TILT_OFFSET = (math.radians(-0.7), math.radians(4.0))   # torso roll/pitch vs IMU+waist (walk03, vs tags)
HEAD_POSE_SIGMA = 0.010        # m, residual height error of a head frame after rim levelling
SRC_HEAD, SRC_EXT = 0, 1
EXT_POSE_SIGMA = 0.005         # m, static external camera after rim levelling


def torso_tilt(rpy, q):
    """Torso roll/pitch (rad) from the pelvis IMU and the waist joints (q indices 13 roll, 14 pitch)."""
    return rpy[0] + q[13] + TORSO_TILT_OFFSET[0], rpy[1] + q[14] + TORSO_TILT_OFFSET[1]


def head_depth_var(Z):
    """D435 depth noise (m^2) vs range Z (m): ~3 mm + 0.4 % Z^2, plus the pose term."""
    return (0.003 + 0.004 * Z * Z) ** 2 + HEAD_POSE_SIGMA ** 2


def stereo_depth_var(Z, fx, baseline, disp_sigma_px=0.25):
    """Stereo depth noise (m^2): sigma_Z = Z^2 * sigma_d / (f * B), plus a floor and the pose term."""
    return (0.003 + Z * Z * disp_sigma_px / (fx * baseline)) ** 2 + EXT_POSE_SIGMA ** 2


def rim_mode(pts, tol_xy=0.015, bin_m=0.01, min_pts=150):
    """Height (box frame z) of the densest 1 cm level among points over the rim-ring footprint, or None.
    Used to find the rim when the camera height is unknown (wrong by up to tens of cm)."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    outer = (x > tol_xy) & (x < st.BOX_L - tol_xy) & (y > tol_xy) & (y < st.BOX_W - tol_xy)
    inner = (x > st.RIM - tol_xy) & (x < st.BOX_L - st.RIM + tol_xy) & (y > st.RIM - tol_xy) & (y < st.BOX_W - st.RIM + tol_xy)
    zr = z[outer & ~inner]
    if len(zr) < min_pts:
        return None
    hist, edges = np.histogram(zr, bins=np.arange(zr.min(), zr.max() + bin_m, bin_m))
    if hist.max() < min_pts // 3:
        return None
    k = int(np.argmax(np.convolve(hist, [1, 1, 1], "same")))
    return float(edges[k] + bin_m / 2)


class WorldModel(threading.Thread):
    def __init__(self, ext=None, log: bool = True, period: float = 0.3, keep_s: float = 4.0, z_torso0: float = -0.05):
        super().__init__(daemon=True)
        self.ext, self.do_log, self.period = ext, log, period
        self.hm = st.HeightMap(keep_s=keep_s, q_per_s=0.02 ** 2)
        self.filter = st.SlabFilter()
        self._lock = threading.Lock()
        self._head = None                  # latest (depth, intr, T_box_opt, t)
        self._slab = None
        self.prior = None
        self.z_torso = z_torso0            # torso origin height above the rim top (m), refined from rim levelling
        self.z_torso_ok = False
        self.t_src = {"head": -1e9, "ext": -1e9}
        self.n_fit = 0
        self.ext_pose = None
        self.head_stats = {"frames": 0, "no_rim": 0, "settling": 0, "mapped": 0}
        self.ext_stats = {"msgs": 0, "no_pose": 0, "mapped": 0}
        self.ext_bias, self.ext_bias_n = 0.0, 0     # external camera height offset vs the head-camera map (m), learned online
        self.ext_bias_src = ""
        self._halt = threading.Event()

    # -- producer side (control loop) -----------------------------------------------------
    def submit_head(self, depth, intr, T_box_opt, t):
        with self._lock:
            self._head = (depth, intr, np.asarray(T_box_opt, float), t)

    def slab(self):
        with self._lock:
            return None if self._slab is None else dict(self._slab)

    def stop(self):
        self._halt.set()

    # -- live worker ---------------------------------------------------------------------------
    def run(self):
        while not self._halt.is_set():
            t0 = time.time()
            try:
                m = self.ext.take() if self.ext is not None else None
                with self._lock:
                    h, self._head = self._head, None
                self.process(time.time(), m, h)
            except Exception as e:                         # never take the robot down because of the world model
                print(f"[worldmodel] {type(e).__name__}: {e}")
            self._halt.wait(max(0.0, self.period - (time.time() - t0)))

    # -- one step (live and replay) ------------------------------------------------------------
    def process(self, now, ext=None, head=None):
        used = []
        if ext is not None:
            self.ext_stats["msgs"] += 1
            if self.do_log:
                self._log_ext(ext)
            if ext.T_box_cam is None:
                self.ext_stats["no_pose"] += 1
            elif ext.grid is not None:
                grid = ext.grid - self._ext_offset(ext.grid, ext.t)
                self.hm.merge(grid, ext.t, var=getattr(ext, "grid_var", None) if getattr(ext, "grid_var", None) is not None
                              else np.full(ext.grid.shape, 0.015 ** 2, np.float32), src=SRC_EXT)
                self.t_src["ext"] = ext.t; self.ext_pose = ext.T_box_cam; used.append("ext"); self.ext_stats["mapped"] += 1
        if head is not None and self._add_head(*head):
            used.append("head")
        if not used:
            return None
        fit = st.fit_slab(self.hm, now, self.prior)
        raw = None
        if fit and "cx" in fit:
            self.prior = fit
            raw = dict(fit)
            accepted = self.filter.update(raw, now)
            raw["accepted"] = accepted
            est = self.filter.state()
            est.update({"t": now, "in_tray": raw.get("in_tray", False), "covered": raw.get("covered"), "raw": raw,
                        "sources": [k for k, ts in self.t_src.items() if now - ts < self.hm.keep_s]})
            with self._lock:
                self._slab = est
            self.n_fit += 1
        if self.do_log:
            self._log_fused(raw, now)
        return raw

    def _ext_offset(self, grid, t, max_age=2.0, min_cells=80):
        """Height offset of an external grid vs cells the head camera saw in the last max_age s (the head map is
        anchored to the rim and agrees with the tags to mm). Rim cells preferred, else any overlap. Smoothed."""
        head = self.hm.seen_by(SRC_HEAD, t, max_age) & ~np.isnan(grid)
        for name, m in (("rim", head & self.hm.rim), ("overlap", head)):
            if m.sum() >= min_cells:
                d = float(np.median(grid[m] - self.hm.z[m]))
                a = 0.5 if self.ext_bias_n < 5 else 0.2
                self.ext_bias = d if self.ext_bias_n == 0 else self.ext_bias + a * (d - self.ext_bias)
                self.ext_bias_n += 1; self.ext_bias_src = name
                break
        return self.ext_bias

    def _add_head(self, depth, intr, T_box_opt, t):
        self.head_stats["frames"] += 1
        T_box_opt = T_box_opt.copy(); T_box_opt[2, 3] = self.z_torso + T_box_opt[2, 3]     # caller passes z relative to the torso
        po = backproject(depth, intr, step=4, z_max=2.0)
        pts = (T_box_opt[:3, :3] @ po.T).T + T_box_opt[:3, 3]
        if not self.z_torso_ok:
            # torso height above the rim not known yet (it depends on the table the tray stands on): the rim top is
            # the dominant flat surface over the rim ring footprint -> take the mode of those heights, any offset
            dz = rim_mode(pts)
            if dz is None:
                self.head_stats["no_rim"] += 1
                return False
            self.z_torso -= dz; T_box_opt[2, 3] -= dz; pts[:, 2] -= dz
        lev = st.rim_level(pts, tol_z=0.05)
        if lev is None:
            self.head_stats["no_rim"] += 1
            return False
        inb = (pts[:, 0] > 0) & (pts[:, 0] < st.BOX_L) & (pts[:, 1] > 0) & (pts[:, 1] < st.BOX_W)
        c0 = float(np.median(lev(pts[inb, 0], pts[inb, 1]))) if inb.any() else lev(st.BOX_L / 2, st.BOX_W / 2)   # over what is seen
        self.z_torso -= 0.3 * c0 if self.z_torso_ok else c0          # learn the torso height from the rim
        self.z_torso_ok = True
        if abs(c0) > 0.04:
            self.head_stats["settling"] += 1
            return False        # still settling (wide search band can lock onto the wrong plane): don't map this frame
        pts[:, 2] -= lev(pts[:, 0], pts[:, 1])
        keep = pts[:, 2] < 0.25
        self.hm.add(pts[keep], t, var=head_depth_var(po[keep, 2]), src=SRC_HEAD)
        self.t_src["head"] = t
        self.head_stats["mapped"] += 1
        return True

    # -- logging (this thread has its own rerun time context) ----------------------------------
    def _log_ext(self, m):
        import rerun as rr
        from .geometry import quat_xyzw
        rr.set_time("wall", timestamp=m.t)
        T = m.T_box_cam
        if T is not None:
            rr.log("world/box/ext_cam", rr.Transform3D(translation=T[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T[:3, :3]))))
        rr.log("world/box/ext_cam", rr.Pinhole(image_from_camera=m.K_rgb, resolution=list(m.rgb_wh), image_plane_distance=0.3))
        if m.jpeg:
            rr.log("world/box/ext_cam/rgb", rr.EncodedImage(contents=m.jpeg, media_type="image/jpeg"))
        if m.depth_png:
            import cv2
            d = cv2.imdecode(np.frombuffer(m.depth_png, np.uint8), cv2.IMREAD_UNCHANGED)
            if d is not None:
                rr.log("ext/depth", rr.DepthImage(d, meter=1000.0, colormap="turbo"))
        if m.cloud is not None and len(m.cloud):
            zc = np.clip((m.cloud[:, 2] + 0.15) / 0.3, 0, 1)
            rr.log("world/box/ext_cloud", rr.Points3D(m.cloud, radii=0.003,
                                                      colors=np.stack([255 * zc, 200 * (1 - np.abs(zc - 0.5) * 2), 255 * (1 - zc)], 1).astype(np.uint8)))
        if m.slab and "cx" in m.slab:
            rr.log("stats/ext/slab_top_cm", rr.Scalars([m.slab["top"] * 100]))
        rr.log("stats/ext/lag_ms", rr.Scalars([(m.t_rx - m.t) * 1000, m.proc_ms]))

    def _log_fused(self, raw, now):
        import rerun as rr
        from .geometry import quat_xyzw, rpy_to_R
        rr.set_time("wall", timestamp=now)
        live = self.hm.live(now); z = self.hm.z
        img = np.full(z.shape + (3,), 30, np.uint8)
        vv = np.clip((z[live] + st.SLAB_T) / (st.SLAB_T + 0.10), 0, 1)
        img[live] = np.stack([255 * vv, 255 * (1 - np.abs(vv - 0.5) * 2), 255 * (1 - vv)], 1).astype(np.uint8)
        rr.log("slab/fused_heightmap", rr.Image(img[::-1]))
        sd = np.sqrt(np.where(live, self.hm.var, np.nan))
        if np.isfinite(sd).any():
            rr.log("slab/fused_sigma", rr.DepthImage(np.nan_to_num(sd[::-1] * 1000, nan=0).astype(np.uint16), meter=1000.0, colormap="viridis"))
        rr.log("stats/ext/bias_cm", rr.Scalars([self.ext_bias * 100]))
        hs = self.head_stats
        rr.log("stats/slab/head_frames", rr.Scalars([hs["frames"], hs["no_rim"], hs["settling"], hs["mapped"]]))
        rr.log("stats/slab/head_z_torso", rr.Scalars([self.z_torso]))
        est = self.slab()
        if raw is not None:
            rr.log("world/box/slab_raw", rr.Boxes3D(centers=[[raw["cx"], raw["cy"], raw["top"] - st.SLAB_T / 2]],
                                                    half_sizes=[[st.SLAB_L / 2, st.SLAB_W / 2, st.SLAB_T / 2]],
                                                    rotations=[rr.RotationAxisAngle(axis=[0, 0, 1], radians=raw["yaw"])],
                                                    colors=[[255, 140, 0] if raw.get("accepted") else [150, 150, 150]], radii=[0.002]))
            rr.log("stats/slab/raw_top_cm", rr.Scalars([raw["top"] * 100]))
        if est is None:
            return
        R3 = rpy_to_R(math.radians(est["tilt_v"]), -math.radians(est["tilt_u"]), est["yaw"])
        rr.log("world/box/slab_fused", rr.Transform3D(translation=[est["cx"], est["cy"], est["top"]], rotation=rr.Quaternion(xyzw=quat_xyzw(R3))))
        sg = est["sigma"]
        rr.log("world/box/slab_fused/block", rr.Boxes3D(centers=[[0, 0, -st.SLAB_T / 2]], half_sizes=[[st.SLAB_L / 2, st.SLAB_W / 2, st.SLAB_T / 2]],
                                                        colors=[[255, 230, 80]],
                                                        labels=[f"slab [{'+'.join(est['sources'])}] {'IN TRAY ' if est.get('in_tray') else ''}"
                                                                f"top {est['top']*100:+.1f}±{sg['top']*100:.1f} cm, offset {est['dx']*100:+.1f}/{est['dy']*100:+.1f}"
                                                                f"±{sg['xy']*100:.1f}, yaw {math.degrees(est['yaw']):+.1f}±{sg['yaw_deg']:.1f}"]))
        rr.log("stats/slab/top_cm", rr.Scalars([est["top"] * 100]))
        rr.log("stats/slab/top_sigma_cm", rr.Scalars([sg["top"] * 100]))
        rr.log("stats/slab/offset_cm", rr.Scalars([est["dx"] * 100, est["dy"] * 100]))
        rr.log("stats/slab/yaw_deg", rr.Scalars([math.degrees(est["yaw"])]))
        rr.log("stats/slab/sources", rr.Scalars([1.0 if "head" in est["sources"] else 0.0, 1.0 if "ext" in est["sources"] else 0.0]))

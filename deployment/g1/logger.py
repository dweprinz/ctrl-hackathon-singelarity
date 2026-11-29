"""Everything observed and commanded goes through here into rerun."""
import json
import math
import time
from pathlib import Path

import numpy as np
import rerun as rr

from .blueprint import default_blueprint
from .geometry import T_2d, quat_xyzw
from .boxfit import BOX_L, BOX_W
from .joints import ARM_SDK_NAMES, GROUPS, HAND_NAMES, JOINT_NAMES
from .types import Action, Obs


def _intensity_colors(i: np.ndarray) -> np.ndarray:
    v = np.clip(i / max(float(np.percentile(i, 95)), 1e-3), 0, 1)
    c = np.empty((len(v), 3), dtype=np.uint8)
    c[:, 0] = (255 * v).astype(np.uint8); c[:, 1] = (255 * (1 - abs(v - 0.5) * 2)).astype(np.uint8); c[:, 2] = (255 * (1 - v)).astype(np.uint8)
    return c


# Fixed mounts from g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf, relative to torso_link (x fwd, y left, z up).
MID360_XYZ, MID360_RPY = (0.0002835, 0.00003, 0.428434), (math.pi, 0.05112069379091391, 0.0)   # upside down!
D435_XYZ, D435_RPY = (0.0576235, 0.01753, 0.42987), (0.0, 0.8307767239493009, 0.0)              # pitched 47.6 deg down


def rpy_to_quat_xyzw(r, p, y):
    """URDF rpy (fixed-axis roll, pitch, yaw: R = Rz(y) Ry(p) Rx(r)) to xyzw quaternion."""
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]


BOX_TOP_Z = 0.80                    # rim top above the floor (world z = 0 on the floor)


class RerunLogger:
    def __init__(self, app_id: str = "g1", save: str | None = None, spawn: bool = False, connect: str | None = None):
        rr.init(app_id)
        sinks = []
        if spawn:
            rr.spawn(connect=False)
            sinks.append(rr.GrpcSink())                       # default localhost:9876
        if connect:
            url = connect if "://" in connect else f"rerun+http://{connect}/proxy"
            sinks.append(rr.GrpcSink(url=url))
        self.save_path = save
        if save:
            Path(save).parent.mkdir(parents=True, exist_ok=True)
            sinks.append(rr.FileSink(save))
        if sinks:
            rr.set_sinks(*sinks)                              # tee: viewer AND file at the same time
        rr.send_blueprint(default_blueprint())
        self._static()

    def _static(self):
        rr.log("obs", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log("obs/lidar", rr.Transform3D(translation=MID360_XYZ, rotation=rr.Quaternion(xyzw=rpy_to_quat_xyzw(*MID360_RPY))), static=True)
        rr.log("obs/cam", rr.Transform3D(translation=D435_XYZ, rotation=rr.Quaternion(xyzw=rpy_to_quat_xyzw(*D435_RPY))), static=True)
        rr.log("obs/torso", rr.TransformAxes3D(0.2), static=True)
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log("world/robot", rr.TransformAxes3D(0.3), static=True)
        rr.log("world/odom", rr.TransformAxes3D(0.15), static=True)
        rr.log("world/robot/xy", rr.SeriesLines(names=["x", "y", "yaw"]), static=True)
        rr.log("act/vel", rr.SeriesLines(names=["vx", "vy", "vyaw"]), static=True)
        rr.log("world/fix_innovation", rr.SeriesLines(names=["dist_m", "dyaw_rad"]), static=True)
        rr.log("world/sigma", rr.SeriesLines(names=["sx", "sy", "syaw"]), static=True)
        rr.log("obs/box/fit", rr.SeriesLines(names=["x", "y", "yaw", "quality"]), static=True)
        rr.log("slab/fill", rr.SeriesLines(names=["fill", "proud", "seen"]), static=True)
        rr.log("slab/z", rr.SeriesLines(names=["z_mean", "z_max", "z_off"]), static=True)
        self._trail = []
        for group, idxs in GROUPS.items():
            names = [JOINT_NAMES[i] for i in idxs]
            for f in ("q", "dq", "tau"):
                rr.log(f"obs/joints/{f}/{group}", rr.SeriesLines(names=names), static=True)
        rr.log("obs/imu/rpy", rr.SeriesLines(names=["roll", "pitch", "yaw"]), static=True)
        rr.log("obs/imu/gyro", rr.SeriesLines(names=["x", "y", "z"]), static=True)
        rr.log("obs/imu/accel", rr.SeriesLines(names=["x", "y", "z"]), static=True)
        rr.log("obs/imu/pose", rr.TransformAxes3D(0.3), static=True)
        rr.log("obs/hand/right", rr.SeriesLines(names=HAND_NAMES[:6]), static=True)
        rr.log("obs/hand/left", rr.SeriesLines(names=HAND_NAMES[6:]), static=True)
        rr.log("act/arm_q", rr.SeriesLines(names=ARM_SDK_NAMES), static=True)
        rr.log("act/arm_err", rr.SeriesLines(names=ARM_SDK_NAMES), static=True)
        rr.log("act/hand/right", rr.SeriesLines(names=HAND_NAMES[:6]), static=True)
        rr.log("act/hand/left", rr.SeriesLines(names=HAND_NAMES[6:]), static=True)

    def meta(self, **kv):
        """One-off run metadata (policy name, backend, send flag...)."""
        rr.log("meta", rr.TextDocument(json.dumps(kv, indent=2, default=str)), static=True)

    def obs(self, o: Obs):
        rr.set_time("t", duration=o.t)
        rr.set_time("wall", timestamp=time.time())
        for group, idxs in GROUPS.items():
            idxs = list(idxs)
            rr.log(f"obs/joints/q/{group}", rr.Scalars(o.q[idxs]))
            rr.log(f"obs/joints/dq/{group}", rr.Scalars(o.dq[idxs]))
            rr.log(f"obs/joints/tau/{group}", rr.Scalars(o.tau[idxs]))
        rr.log("obs/imu/rpy", rr.Scalars(o.rpy))
        rr.log("obs/imu/gyro", rr.Scalars(o.gyro))
        rr.log("obs/imu/accel", rr.Scalars(o.accel))
        rr.log("obs/imu/pose", rr.Transform3D(rotation=rr.Quaternion(xyzw=o.quat_xyzw)))
        if not np.isnan(o.hand_q).all():
            rr.log("obs/hand/right", rr.Scalars(o.hand_q[:6]))
            rr.log("obs/hand/left", rr.Scalars(o.hand_q[6:]))
        rr.log("obs/motor_temp_max", rr.Scalars([float(o.motor_temp.max())]))

    def cam(self, o: Obs, intr=None, jpeg_quality: int = 80):
        if o.rgb is None:
            return
        rr.set_time("t", duration=o.t)
        rr.set_time("wall", timestamp=time.time())
        h, w = o.rgb.shape[:2]
        if intr is not None and not getattr(self, "_pinhole_done", False):
            fx, fy, cx, cy = intr
            rr.log("obs/cam", rr.Pinhole(focal_length=[fx, fy], principal_point=[cx, cy], width=w, height=h, camera_xyz=rr.ViewCoordinates.FLU, image_plane_distance=0.5), static=True)
            self._pinhole_done = True
        rr.log("obs/cam/rgb", rr.Image(o.rgb).compress(jpeg_quality=jpeg_quality))
        if o.depth is not None:
            rr.log("obs/cam/depth", rr.DepthImage(o.depth, meter=1000.0, depth_range=(0.2, 3.0)))

    def tags_static(self, tags: dict, size: float, sizes: dict | None = None):
        for i, T in tags.items():
            size_i = (sizes or {}).get(i, size)
            rr.log(f"world/tags/{i}", rr.Transform3D(translation=T[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T[:3, :3]))), static=True)
            rr.log(f"world/tags/{i}/marker", rr.Boxes3D(half_sizes=[[size_i / 2, size_i / 2, 0.002]], labels=[f"tag {i}"]), static=True)

    def goal(self, x, y, yaw):
        rr.log("world/goal", rr.Transform3D(translation=[x, y, 0], rotation=rr.Quaternion(xyzw=quat_xyzw(T_2d(0, 0, yaw)[:3, :3]))), static=True)
        rr.log("world/goal/marker", rr.Points3D([[0, 0, 0]], radii=0.08, colors=[[0, 255, 0]], labels=["goal"]), static=True)

    def pose(self, o: Obs, localizer=None):
        rr.set_time("t", duration=o.t)
        if localizer is not None and localizer.have_fix:
            sx, sy, syaw = localizer.sigma()
            rr.log("world/robot/sigma", rr.Ellipsoids3D(half_sizes=[[2 * sx, 2 * sy, 0.01]], colors=[[80, 160, 255, 60]]))
            rr.log("world/sigma", rr.Scalars([sx, sy, syaw]))
        if o.odom_xyyaw is not None:
            x, y, yaw = o.odom_xyyaw
            rr.log("world/odom", rr.Transform3D(translation=[x, y, 0], rotation=rr.Quaternion(xyzw=quat_xyzw(T_2d(0, 0, yaw)[:3, :3]))))
        if o.world_xyyaw is not None:
            x, y, yaw = o.world_xyyaw
            rr.log("world/robot", rr.Transform3D(translation=[x, y, 0], rotation=rr.Quaternion(xyzw=quat_xyzw(T_2d(0, 0, yaw)[:3, :3]))))
            rr.log("world/robot/xy", rr.Scalars([x, y, yaw]))
            rr.log("world/fix_fresh", rr.Scalars([1.0 if o.fix_fresh else 0.0]))
            if not self._trail or abs(self._trail[-1][0] - x) + abs(self._trail[-1][1] - y) > 0.02:
                self._trail.append((x, y, 0.0))
                self._trail = self._trail[-2000:]
                rr.log("world/trail", rr.LineStrips3D([self._trail], colors=[[80, 160, 255]]))

    def box(self, o: Obs, fit, box_world):
        rr.set_time("t", duration=o.t)
        from .boxfit import BOX_H, BOX_L, BOX_W
        if fit is not None:
            rr.log("obs/box", rr.Transform3D(translation=[fit.x, fit.y, fit.z_rim - BOX_H / 2], rotation=rr.Quaternion(xyzw=quat_xyzw(T_2d(0, 0, fit.yaw)[:3, :3]))))
            rr.log("obs/box/outline", rr.Boxes3D(half_sizes=[[BOX_L / 2, BOX_W / 2, BOX_H / 2]], colors=[[255, 180, 60]], labels=[f"box q{fit.quality:.2f} {fit.size[0]:.2f}x{fit.size[1]:.2f}"]))
            rr.log("obs/box/fit", rr.Scalars([fit.x, fit.y, fit.yaw, fit.quality]))
        if box_world is not None:
            x, y, yaw = box_world          # box frame: origin = near-left outer corner, z = 0 at the rim top (0.80 m above the floor)
            rr.log("world/box", rr.Transform3D(translation=[x, y, BOX_TOP_Z], rotation=rr.Quaternion(xyzw=quat_xyzw(T_2d(0, 0, yaw)[:3, :3]))))
            rr.log("world/box/outline", rr.Boxes3D(centers=[[BOX_L / 2, BOX_W / 2, -BOX_H / 2]], half_sizes=[[BOX_L / 2, BOX_W / 2, BOX_H / 2]], colors=[[255, 180, 60]], labels=["mock-up"]))
            rr.log("world/box/axes", rr.TransformAxes3D(0.2), static=True)

    def slab(self, o: Obs, est, box_world):
        """Height map as an image, slab rectangle + cavity points in the world (box pose known)."""
        from .slab import CAV_D, CELL, RIM
        rr.set_time("t", duration=o.t)
        h = est.hmap
        img = np.full(h.shape + (3,), 40, np.uint8)
        seen = ~np.isnan(h)
        v = np.clip((h[seen] + CAV_D) / (CAV_D + 0.08), 0, 1)            # base -> 0, 8 cm proud -> 1
        img[seen] = np.stack([(255 * v), (255 * (1 - np.abs(v - 0.5) * 2)), (255 * (1 - v))], 1).astype(np.uint8)
        img[est.slab_mask] = np.maximum(img[est.slab_mask], 60)
        rr.log("slab/heightmap", rr.Image(img[::-1]))                        # y up in the box frame
        rr.log("slab/fill", rr.Scalars([est.fill_frac, est.proud_frac, est.seen_frac]))
        rr.log("slab/z", rr.Scalars([est.z_mean, est.z_max, est.z_off]))
        if box_world is not None:          # everything below is already in the box frame (origin corner, z = 0 rim top)
            if est.points is not None:
                pts = est.points
                vv = np.clip((pts[:, 2] + CAV_D) / (CAV_D + 0.08), 0, 1)
                cols = np.stack([255 * vv, 255 * (1 - np.abs(vv - 0.5) * 2), 255 * (1 - vv)], 1).astype(np.uint8)
                rr.log("world/box/cavity", rr.Points3D(pts, radii=0.004, colors=cols))
            if est.rect is not None:
                cx, cy, ryaw, L, W = est.rect
                zc = est.z_mean if est.z_mean == est.z_mean else 0.0
                rr.log("world/box/slab", rr.Transform3D(translation=[cx, cy, zc], rotation=rr.RotationAxisAngle(axis=[0, 0, 1], radians=ryaw)))
                rr.log("world/box/slab/outline", rr.Boxes3D(half_sizes=[[L / 2, W / 2, 0.01]], colors=[[255, 230, 80]], labels=[f"slab fill {est.fill_frac:.0%} proud {est.proud_frac:.0%}"]))
            else:
                rr.log("world/box/slab/outline", rr.Clear(recursive=True))

    def aruco(self, o: Obs, sightings, fix, accepted=None, localizer=None):
        rr.set_time("t", duration=o.t)
        if sightings:
            rr.log("obs/cam/rgb/aruco", rr.Boxes2D(mins=[s.corners.min(0) for s in sightings],
                                                   sizes=[s.corners.max(0) - s.corners.min(0) for s in sightings],
                                                   labels=[f"{s.id} {s.dist:.2f}m" for s in sightings], colors=[[255, 200, 0]]))
            for s in sightings:
                Tt = s.T_opt_tag
                rr.log(f"obs/cam/tags/{s.id}", rr.Transform3D(translation=Tt[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(Tt[:3, :3]))))
                rr.log(f"obs/cam/tags/{s.id}/axes", rr.TransformAxes3D(0.1), static=True)
        else:
            rr.log("obs/cam/rgb/aruco", rr.Clear(recursive=False))
        if fix is not None:
            col = [255, 80, 80] if accepted is not False else [120, 120, 120]
            rr.log("world/fix", rr.Points3D([[fix[0], fix[1], 0.0]], radii=0.03, colors=[col]))
        if localizer is not None and fix is not None:
            rr.log("world/fix_innovation", rr.Scalars([localizer.last_innovation[0], localizer.last_innovation[1]]))
            rr.log("world/fix_rejected_total", rr.Scalars([float(localizer.n_rejected)]))

    def lidar(self, o: Obs, max_points: int = 20000):
        if o.lidar is None:
            return
        rr.set_time("t", duration=o.t)
        rr.set_time("wall", timestamp=time.time())
        pts = o.lidar if len(o.lidar) <= max_points else o.lidar[:: len(o.lidar) // max_points + 1]
        rr.log("obs/lidar", rr.Points3D(pts[:, :3], radii=0.01, colors=_intensity_colors(pts[:, 3])))

    def act(self, a: Action, o: Obs, sent: bool, weight_applied: float):
        rr.set_time("t", duration=o.t)
        rr.set_time("wall", timestamp=time.time())
        if a.arm_q is not None:
            rr.log("act/arm_q", rr.Scalars(a.arm_q))
            rr.log("act/arm_err", rr.Scalars(a.arm_q - o.arm_q))
        if a.hand_q is not None:
            rr.log("act/hand/right", rr.Scalars(a.hand_q[:6]))
            rr.log("act/hand/left", rr.Scalars(a.hand_q[6:]))
        if a.vel is not None:
            rr.log("act/vel", rr.Scalars(list(a.vel)))
        rr.log("act/weight", rr.Scalars([weight_applied]))
        rr.log("act/sent", rr.Scalars([1.0 if sent else 0.0]))
        if a.info:
            rr.log("act/info", rr.TextLog(json.dumps(a.info, default=str)))

    def text(self, msg: str, level: str = "INFO"):
        rr.log("log", rr.TextLog(msg, level=level))

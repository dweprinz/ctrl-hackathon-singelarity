"""G1Robot: the one object a policy runner talks to. Every observe()/act() is logged."""
import math
import time

import numpy as np

from .backends import Backend, DdsBackend, SimBackend
from .aruco import ArucoLocalizer
from .camera import make_camera
from .boxfit import BOX_H, BOX_L, BOX_W, fit_box
from .geometry import MID360_RPY, MID360_XYZ, T, T_2d, T_rpy, T_TORSO_OPT, inv, pose2d, rpy_to_R
from .localizer import Localizer, tag_R
from . import slab as slabmod
from .logger import RerunLogger
from .types import Action, Obs
from .worldmodel import WorldModel, torso_tilt


class G1Robot:
    def __init__(self, backend: str = "sim", iface: str | None = None, send: bool = False,
                 hz: float = 50.0, weight_ramp_s: float = 2.0, camera: str = "none", cam_hz: float = 15.0,
                 lidar: bool = False, lidar_hz: float = 5.0,
                 walk: bool = False, tags: str | None = None, goal: tuple | None = None,
                 max_vel: tuple = (0.3, 0.2, 0.5), cam_latency: float = 0.12, assume_world_is_odom: bool = False,
                 box_fit: bool = False, box_world: tuple | None = None, slab: bool = False, extcam: str | None = None,
                 save: str | None = None, spawn: bool = False, connect: str | None = None, app_id: str = "g1"):
        self.hz = hz
        self.dt = 1.0 / hz
        self.weight_ramp_s = weight_ramp_s
        self.send = send if backend == "dds" else True
        self.log = RerunLogger(app_id=app_id, save=save, spawn=spawn, connect=connect)
        self.backend: Backend = SimBackend(hz=hz) if backend == "sim" else DdsBackend(iface, send, lidar=lidar, walk=walk)
        self.lidar = lidar and backend == "dds"
        self.lidar_period = 1.0 / lidar_hz
        self._t_last_lidar = -1e9
        self.camera = make_camera(camera)
        self.max_vel = max_vel
        self.cam_latency = cam_latency      # s from exposure to here (encode + TCP + decode + thread hop), pairs fixes with past odom
        self.aruco = ArucoLocalizer(tags) if tags else None
        self.assume_world_is_odom = assume_world_is_odom or (tags is not None and camera == "none" and backend == "sim")
        self.localizer = Localizer(sigma_d=0.30, sigma_yaw_per_m=0.02, sigma_yaw_per_rad=0.03)   # walk03: G1 odom ~30 % distance error
        self._t_prev_obs = None
        self.box_fit = box_fit                      # fit the mock-up rectangle in every lidar scan
        if box_world is None and tags is not None:
            box_world = (0.0, 0.0, 0.0)             # tag layout (config/tags_box.json) IS the box frame
        self.box_world = box_world                  # (x, y, yaw) of the box in the world frame, if known (tags on it -> from layout)
        self.last_box = None                        # last BoxFit in torso frame
        self.slab = slab                            # depth height map over the cavity whenever box_world + pose are known
        self.last_slab = None
        self._z_off_prior = None
        self.slab_period = 0.2                      # s, the estimate costs ~37 ms
        self._t_last_slab = -1e9
        self.n_box = 0
        self._last_intr = None
        self._T_torso_lidar = T_rpy(MID360_XYZ, MID360_RPY)
        # slab world model: head depth + external camera merged in one box-frame height map, own thread
        self.world = None
        if slab or extcam:
            ext = None
            if extcam:
                from .extcam import ExtCamClient
                ext = ExtCamClient(extcam); ext.start()
            self.world = WorldModel(ext=ext, log=True); self.world.start()
        if self.aruco:
            self.log.tags_static(self.aruco.tags, self.aruco.size, self.aruco.sizes)
        if goal is not None:
            self.log.goal(*goal)
        self.cam_period = 1.0 / cam_hz
        self._t_last_cam = -1e9
        self.log.meta(backend=backend, iface=iface, send=self.send, hz=hz, camera=camera, lidar=lidar, started=time.strftime("%Y-%m-%d %H:%M:%S"))
        self._t_first_act = None
        self._last_obs: Obs | None = None
        self.step = 0

    # -- loop API -----------------------------------------------------------
    def wait_ready(self, timeout: float = 10.0) -> Obs:
        t0 = time.time()
        while time.time() - t0 < timeout:
            o = self.backend.read()
            if o is not None:
                self.log.text("robot ready")
                return o
            time.sleep(0.1)
        raise TimeoutError("no state from robot. Check --iface, 192.168.123.x subnet, robot powered.")

    def observe(self) -> Obs:
        o = self.backend.read()
        if o is None:
            o = self._last_obs
        self._last_obs = o
        self.log.obs(o)
        if self.camera is not None and o.t - self._t_last_cam >= self.cam_period:
            rgb, depth, intr = self.camera.read()
            if rgb is not None:
                t_capture = time.time() - self.cam_latency
                o.rgb, o.depth = rgb, depth
                self.log.cam(o, intr)
                self._t_last_cam = o.t
                if (self.world is not None and self.slab and depth is not None and intr is not None and self.box_world is not None
                        and self.localizer.have_fix and o.t - self._t_last_slab >= self.slab_period):
                    self._t_last_slab = o.t
                    roll, pitch = torso_tilt(o.rpy, o.q)
                    T_world_torso = T_2d(*self.localizer.pose()) @ T(rpy_to_R(roll, pitch, 0.0))   # z: learned in the world model
                    self.world.submit_head(depth, intr, inv(T_2d(*self.box_world)) @ T_world_torso @ T_TORSO_OPT, t_capture)
                if self.aruco and intr is not None:
                    sightings = self.aruco.detect(rgb, intr)
                    fix = self.aruco.torso_in_world(sightings)
                    accepted = None
                    if fix is not None and o.odom_xyyaw is not None:
                        odom_then = self.backend.odom_at(t_capture) if hasattr(self.backend, "odom_at") else o.odom_xyyaw
                        known = [s_ for s_ in sightings if s_.id in self.aruco.tags]
                        R = tag_R(float(np.mean([s_.dist for s_ in known])), len(known)) if known else None
                        accepted = self.localizer.update_fix(fix, R=R, odom_then=odom_then)
                    self.log.aruco(o, sightings, fix, accepted, self.localizer)
        if self._t_prev_obs is not None:
            self.localizer.update_time(o.t - self._t_prev_obs, sigma_xy_per_s=0.01, sigma_yaw_per_s=0.005)   # sway / standing drift
        self._t_prev_obs = o.t
        if o.odom_xyyaw is not None:
            self.localizer.update_odom(o.odom_xyyaw)                  # EKF predict
        if self.assume_world_is_odom and o.odom_xyyaw is not None:
            self.localizer.update_fix(o.odom_xyyaw)                   # debug: pretend world == odom
        o.lidar = None                              # backend.read() may hand back the previous Obs: never refit an old scan
        if self.lidar and o.t - self._t_last_lidar >= self.lidar_period:
            scan = self.backend.take_lidar()        # taken BEFORE the box fit (it used to come after, so the fit saw no scan)
            if scan is not None:
                o.lidar = scan
                self.log.lidar(o)
                self._t_last_lidar = o.t
        if o.lidar is not None and self.box_fit:
            prior = None
            if self.box_world is not None and self.localizer.have_fix:
                prior = pose2d(inv(T_2d(*self.localizer.pose())) @ T_2d(*self.box_world))[2]
            roll, pitch = torso_tilt(o.rpy, o.q)
            M = rpy_to_R(roll, pitch, 0.0) @ self._T_torso_lidar[:3, :3]                 # livox frame -> levelled torso frame
            pts = (M @ o.lidar[:, :3].T).T + rpy_to_R(roll, pitch, 0.0) @ self._T_torso_lidar[:3, 3]
            fit = fit_box(pts.astype(np.float32), prior_yaw=prior)
            if fit is not None and fit.quality > 0.3:
                self.last_box = fit
                self.n_box += 1
                if self.box_world is not None:
                    # box seen from the torso + box known in the world -> where the torso is in the world
                    T_torso_box = T_2d(*fit.origin)
                    z = pose2d(T_2d(*self.box_world) @ inv(T_torso_box))
                    s_ = (0.05 + 0.04 * math.hypot(fit.x, fit.y)) / max(fit.quality, 0.4)   # walk03: levelled fits 5-12 cm vs tags
                    R = np.diag([s_ * s_, s_ * s_, math.radians(5.0) ** 2])
                    self.localizer.update_fix(z, R=R)
                elif self.localizer.have_fix:
                    # box not known yet: place it in the world from the current pose estimate
                    self.box_world = pose2d(T_2d(*self.localizer.pose()) @ T_2d(*fit.origin))
                    self.log.text(f"box placed in world at {tuple(round(v, 3) for v in self.box_world)}")
            self.log.box(o, fit, self.box_world)
        if self.world is not None:
            o.slab = self.world.slab()
        if self.localizer.have_fix:
            o.world_xyyaw = self.localizer.pose()
            o.fix_fresh = not self.localizer.stale()
        self.log.pose(o, self.localizer)
        return o

    def act(self, a: Action | None) -> float:
        """Apply action. Returns the arm_sdk weight actually applied (ramped in from 0)."""
        o = self._last_obs
        if a is None:
            a = Action.noop()
        if self._t_first_act is None:
            self._t_first_act = o.t
        ramp = min(1.0, (o.t - self._t_first_act) / self.weight_ramp_s) if self.weight_ramp_s > 0 else 1.0
        w = float(np.clip(a.weight, 0, 1)) * ramp
        if a.arm_q is not None:
            self.backend.send_arm(a.arm_q, a.arm_kp, a.arm_kd, a.arm_tau_ff, w)
        if a.hand_q is not None:
            self.backend.send_hand(a.hand_q)
        if a.vel is not None:
            vx, vy, vyaw = (float(np.clip(v, -m, m)) for v, m in zip(a.vel, self.max_vel))
            a.vel = (vx, vy, vyaw)
            self.backend.send_vel(vx, vy, vyaw)
        self.log.act(a, o, sent=self.send, weight_applied=w)
        self.step += 1
        return w

    def sleep_to_rate(self, t_loop_start: float):
        rem = self.dt - (time.time() - t_loop_start)
        if rem > 0:
            time.sleep(rem)

    def close(self):
        self.log.text("closing, releasing arm_sdk")
        self.backend.close()
        if self.camera is not None:
            self.camera.close()
        if self.world is not None:                  # stop the world-model thread (and the extcam client) before rerun flushes
            self.world.stop(); self.world.join(timeout=2.0)
            if self.world.ext is not None:
                self.world.ext.stop(); self.world.ext.join(timeout=2.0)
        if self.log.save_path:
            print(f"saved {self.log.save_path}  ->  uv run rerun {self.log.save_path}")

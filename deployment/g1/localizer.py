"""3-state EKF for the robot's 2D pose (x, y, yaw) in the world (tag/box) frame.

predict:  odometry delta between consecutive rt/odommodestate poses, applied in the body frame.
          Process noise grows with distance walked and angle turned, so uncertainty inflates during
          odom-only stretches and the next absolute fix is trusted accordingly.
update:   any absolute (x, y, yaw) measurement with its own covariance R: ArUco tags, box seen by
          lidar, ... Chi-square gate on the Mahalanobis distance; a run of rejections means the state
          is wrong (robot carried, odom reset) and the next fix re-initialises the filter.
"""
import math
import time

import numpy as np

from .geometry import T_2d, inv, pose2d, wrap

CHI2_GATE = 16.3          # chi-square 0.999, 3 dof: loose, odom drift is systematic not white


def _delta(odom_prev, odom_now):
    """Body-frame motion between two odom poses: (dx, dy, dyaw)."""
    return pose2d(inv(T_2d(*odom_prev)) @ T_2d(*odom_now))


def _compose(pose, d):
    """pose (x, y, yaw) advanced by body-frame delta d."""
    x, y, yaw = pose
    dx, dy, dyaw = d
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * dx - s * dy, y + s * dx + c * dy, wrap(yaw + dyaw))


class Localizer:
    def __init__(self, stale_s: float = 3.0, sigma_d: float = 0.10, sigma_yaw_per_m: float = 0.08,
                 sigma_yaw_per_rad: float = 0.10, floor_q: tuple = (0.002, 0.002, 0.001), gate_reject_max: int = 4):
        self.x = np.zeros(3)               # (x, y, yaw) in world
        self.P = np.eye(3) * 1e6           # unknown until the first fix
        self.have_fix = False
        self.stale_s = stale_s
        self.sigma_d, self.sigma_yaw_per_m, self.sigma_yaw_per_rad = sigma_d, sigma_yaw_per_m, sigma_yaw_per_rad
        self.floor_q = np.array(floor_q)
        self.gate_reject_max = gate_reject_max
        self._odom_prev = None
        self._odom_now = None
        self.t_fix = -1e9
        self.n_fix = self.n_rejected = 0
        self._rejects_in_a_row = 0
        self.last_innovation = (0.0, 0.0)
        self.last_mahal = 0.0
        self.dist_since_fix = 0.0

    # ------------------------------------------------------------------ predict
    def update_odom(self, odom_xyyaw):
        """Call every loop with the latest odometry pose. Before the first fix it only tracks odom."""
        self._odom_now = tuple(odom_xyyaw)
        if self._odom_prev is None:
            self._odom_prev = self._odom_now
            return
        d = _delta(self._odom_prev, self._odom_now)
        self._odom_prev = self._odom_now
        dist, dyaw = math.hypot(d[0], d[1]), abs(d[2])
        self.dist_since_fix += dist
        if not self.have_fix:
            return
        yaw = self.x[2]
        c, s = math.cos(yaw), math.sin(yaw)
        self.x = np.array(_compose(tuple(self.x), d))
        F = np.array([[1, 0, -s * d[0] - c * d[1]], [0, 1, c * d[0] - s * d[1]], [0, 0, 1]])
        sd = self.sigma_d * dist
        syaw = self.sigma_yaw_per_m * dist + self.sigma_yaw_per_rad * dyaw
        Q = np.diag([sd * sd, sd * sd, syaw * syaw]) + np.diag(self.floor_q ** 2) * (dist > 1e-4 or dyaw > 1e-4)
        self.P = F @ self.P @ F.T + Q

    def update_time(self, dt: float, sigma_xy_per_s: float = 0.05, sigma_yaw_per_s: float = 0.03):
        """Predict without odometry: random walk, uncertainty grows with time (robot standing / swaying)."""
        if not self.have_fix or dt <= 0:
            return
        q = np.array([sigma_xy_per_s * dt, sigma_xy_per_s * dt, sigma_yaw_per_s * dt]) ** 2
        self.P = self.P + np.diag(q)

    # ------------------------------------------------------------------ update
    def update_fix(self, world_xyyaw, R=None, odom_then=None, t: float | None = None) -> bool:
        """Absolute pose measurement. R = 3x3 covariance (default 5 cm, 2 deg). odom_then = odometry
        pose at the time the measurement was taken; the measurement is moved forward to now."""
        z = tuple(world_xyyaw)
        if odom_then is not None and self._odom_now is not None:
            z = _compose(z, _delta(tuple(odom_then), self._odom_now))
        z = np.array(z)
        R = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(2) ** 2]) if R is None else np.asarray(R)
        now = time.time() if t is None else t
        if not self.have_fix or self._rejects_in_a_row >= self.gate_reject_max:
            self.x, self.P = z.copy(), R.copy()
            self.have_fix = True
            self._rejects_in_a_row = 0
            self.last_innovation, self.last_mahal = (0.0, 0.0), 0.0
        else:
            nu = z - self.x
            nu[2] = wrap(nu[2])
            S = self.P + R
            m2 = float(nu @ np.linalg.solve(S, nu))
            self.last_innovation, self.last_mahal = (float(math.hypot(nu[0], nu[1])), float(abs(nu[2]))), m2
            if m2 > CHI2_GATE:
                self._rejects_in_a_row += 1
                self.n_rejected += 1
                return False
            self._rejects_in_a_row = 0
            K = self.P @ np.linalg.inv(S)
            self.x = self.x + K @ nu
            self.x[2] = wrap(self.x[2])
            self.P = (np.eye(3) - K) @ self.P
        self.t_fix = now
        self.n_fix += 1
        self.dist_since_fix = 0.0
        return True

    # ------------------------------------------------------------------ read
    def pose(self):
        return (float(self.x[0]), float(self.x[1]), float(self.x[2]))

    def world_pose(self, odom_xyyaw=None):
        """Compat with the old interface: current filtered pose (odom is consumed via update_odom)."""
        return self.pose()

    def sigma(self):
        """1-sigma (x, y, yaw) from the covariance."""
        return tuple(float(math.sqrt(max(v, 0.0))) for v in np.diag(self.P))

    def stale(self, t: float | None = None) -> bool:
        return (time.time() if t is None else t) - self.t_fix > self.stale_s


def tag_R(dist_m: float, n_tags: int = 1):
    """Measurement covariance for an ArUco fix. From render tests (hackathon-50): 160 mm floor tags
    1-5 cm / <0.5 deg at 1.4-3 m, 50 mm rim tags 3-9 cm / <1.1 deg at 0.25-1.2 m."""
    s = (0.03 + 0.025 * dist_m) / math.sqrt(n_tags)
    syaw = math.radians(1.0 + 1.5 * dist_m) / math.sqrt(n_tags)
    return np.diag([s * s, s * s, syaw * syaw])

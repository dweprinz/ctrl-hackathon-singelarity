"""Box pose from the DEPTH camera at close range (robot standing at the mock-up).

Up close the lidar is weak (blind zone, grazing angles) but the depth cloud is dense: the cavity
base (OSB, 1.21 x 0.5175 m) or the rim top (1.31 x 0.6175 m ring) is the dominant flat surface in
view. Steps:
  depth -> points in the torso frame (URDF mount as a rough guess) -> RANSAC the dominant
  near-horizontal planes -> level the cloud by the MEASURED normal (the mount angle is not trusted,
  recording 04 showed a 9 deg tilt) -> min-area rectangle of the plane inliers -> match against the
  cavity or the rim size -> box frame (origin near-left outer corner, z = 0 at the rim top).
Yaw is taken mod 180 deg; the branch is chosen so that the box +y axis points away from the robot
(the near long side faces the torso), which is how the robot stands at the tray.
"""
import math
from dataclasses import dataclass

import numpy as np

from .boxfit import BOX_H, BOX_L, BOX_W, min_area_rect
from .geometry import T, T_TORSO_OPT, inv, rpy_to_R
from .slab import CAV_D, CAV_L, CAV_W, RIM, backproject


@dataclass
class BoxDepthFit:
    T_torso_box: np.ndarray      # 4x4: box frame (origin corner, rim top z = 0) in the torso frame
    surface: str                 # "base" or "rim": which plane the rectangle came from
    size: tuple                  # rectangle found (L, W)
    tilt_deg: float              # plane tilt vs the assumed torso horizontal
    n_inliers: int
    quality: float               # 0..1 size match

    def T_box_opt(self, rpy=(0.0, 0.0, 0.0)):
        """Optical frame -> box frame, consistent with the IMU-levelled torso frame used in the fit."""
        return inv(self.T_torso_box) @ T(rpy_to_R(rpy[0], rpy[1], 0.0)) @ T_TORSO_OPT

    @property
    def origin(self):
        """(x, y, yaw) of the box origin in the torso frame (2D), for the localizer."""
        M = self.T_torso_box
        return (float(M[0, 3]), float(M[1, 3]), math.atan2(M[1, 0], M[0, 0]))


def _ransac_plane(P, iters=150, thresh=0.01, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    best = None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n[2] < 0:
            n = -n
        if n[2] < 0.85:                       # only near-horizontal planes (within ~32 deg)
            continue
        d = -n @ s[0]
        cnt = int((np.abs(P @ n + d) < thresh).sum())
        if best is None or cnt > best[0]:
            best = (cnt, n, d)
    return best


def _level_frame(n):
    """Rotation that maps plane normal n to +z (minimal rotation)."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s = np.linalg.norm(v)
    c = float(n @ z)
    if s < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def _planes(P, k=5, rng=None, thresh=0.006):   # 6 mm: the cavity base sits only 12 mm above the table top
    """Up to k near-horizontal planes by sequential RANSAC: list of (n, d, inlier_mask_on_P)."""
    out = []
    rest_mask = np.ones(len(P), bool)
    for _ in range(k):
        rest = P[rest_mask]
        if len(rest) < 400:
            break
        pl = _ransac_plane(rest, rng=rng, thresh=thresh, iters=250)
        if pl is None or pl[0] < 300:
            break
        _, n, d = pl
        inl = np.abs(P @ n + d) < thresh
        out.append((n, d, inl))
        rest_mask &= ~inl
    return out


def fit_box_depth(depth_mm, intr, rpy=(0.0, 0.0, 0.0), step: int = 2, z_min: float = -0.6, z_max: float = 0.3,
                  max_tilt_deg: float = 15.0, pair_angle_deg: float = 12.0, pair_dz_tol: float = 0.03,
                  x_prior: float | None = None) -> BoxDepthFit | None:
    """Close-range box pose. With a batt in the cavity the base is partly covered, so sizes cannot be matched
    exactly. What is reliable: the rim/base plane PAIR (height + tilt), the yaw of the long edges, and the
    position ACROSS the box from the base's near edge. The position ALONG the box (x) is only reliable when
    both ends are in view (rectangle length > 1.1 m); otherwise `x_prior` (lidar / EKF) is used if given.
    """
    pts = backproject(depth_mm, intr, step=step, z_min=0.2, z_max=2.5)
    M = T(rpy_to_R(rpy[0], rpy[1], 0.0)) @ T_TORSO_OPT
    P = (M[:3, :3] @ pts.T).T + M[:3, 3]
    P = P[(P[:, 2] > z_min) & (P[:, 2] < z_max)]
    if len(P) < 500:
        return None
    planes = [pl for pl in _planes(P, k=6, rng=np.random.default_rng(0))
              if math.degrees(math.acos(min(1.0, float(pl[0][2])))) <= max_tilt_deg]
    if not planes:
        return None
    # ---- pair: lower = base (largest), upper = rim, CAV_D apart along the base normal
    best = None
    for i, (n1, d1, in1) in enumerate(planes):
        for j, (n2, d2, in2) in enumerate(planes):
            if i == j or float(n1 @ n2) < math.cos(math.radians(pair_angle_deg)):
                continue
            h = float(np.median(P[in2] @ n1 + d1))               # height of plane j's points above plane i
            if abs(h - CAV_D) > pair_dz_tol:
                continue
            score = in1.sum() + in2.sum()
            if best is None or score > best[0]:
                best = (score, i, j, h)
    if best is not None:
        _, i, j, h = best
        n, d, base_inl = planes[i]; rim_inl = planes[j][2]
        q = 0.6
        surface = "pair"
    else:
        n, d, base_inl = planes[0]                                   # largest plane, assume base
        rim_inl = np.zeros(len(P), bool); h = CAV_D; q = 0.2; surface = "base"
    R = _level_frame(n)
    Lb = (R @ P[base_inl].T).T
    yaw, (cx, cy), (Lr, Wr) = min_area_rect(Lb[:, :2])
    z_base = float(np.median(Lb[:, 2]))
    z_rim = z_base + h
    # yaw branch: box +y away from the torso (robot stands at the near long side)
    c, s_ = math.cos(yaw), math.sin(yaw)
    if np.array([-s_, c]) @ np.array([cx, cy]) < 0:
        yaw += math.pi; c, s_ = math.cos(yaw), math.sin(yaw)
    # near edge of the base (its lowest v in the box frame) -> box y origin: that edge is at y = RIM
    v = -Lb[:, 0] * s_ + Lb[:, 1] * c
    u = Lb[:, 0] * c + Lb[:, 1] * s_
    v_near = float(np.percentile(v, 2)); u_lo, u_hi = float(np.percentile(u, 2)), float(np.percentile(u, 98))
    x_reliable = (u_hi - u_lo) > 1.10
    if x_reliable:
        u0 = u_lo - RIM                                               # left end visible: base starts at x = RIM
        q += 0.3
    elif x_prior is not None:
        u0 = x_prior
    else:
        u0 = (u_lo + u_hi) / 2 - BOX_L / 2                            # centre the box on what is visible
    v0 = v_near - RIM
    ox, oy = u0 * c - v0 * s_, u0 * s_ + v0 * c
    T_torso_box = T(R.T) @ T(rpy_to_R(0, 0, yaw), (ox, oy, z_rim))
    tilt = math.degrees(math.acos(min(1.0, float(n[2]))))
    return BoxDepthFit(T_torso_box, surface, (float(u_hi - u_lo), float(Wr)), tilt, int(base_inl.sum() + rim_inl.sum()), float(q))

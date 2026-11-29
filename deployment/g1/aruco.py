"""ArUco tags on the wooden frame -> where the robot (torso) is in the frame's coordinate system.

Layout file (json): {"dictionary": "DICT_4X4_50", "size_m": 0.10,
                     "tags": {"0": [x, y, z, yaw_deg], "10": [x, y, z, yaw_deg, size_m],
                              "6": [x, y, z, yaw_deg, size_m, roll_deg, spin_deg], ...}}
Keys starting with "_" are comments. Entries:
    x, y, z    centre of the black square in the world frame
    yaw_deg    direction of the marker's printed +x arrow (top-left -> top-right corner) in the world
    size_m     optional, black-square side (default: top-level size_m)
    roll_deg   optional, default 0 = lying flat, face up. 90 = standing upright, printed top edge up,
               face looking along world -y rotated by yaw (yaw 0: a tag on the near side of the frame,
               facing the robot).
    spin_deg   optional, turn of the printed square in its own plane (counter-clockwise looking at
               it), for a tag mounted rotated; scripts/tag_survey.py fills it in.
    Orientation = Rz(yaw) @ Rx(roll) @ Rz(spin). size_m may be null to use the default.
"""
import json
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import T, T_TORSO_OPT, inv, pose2d, rpy_to_R


MAX_TILT_DEG = 25.0  # measured vs known tag tilt; covers robot pitch/roll while walking + waist pitch


@dataclass
class TagSighting:
    id: int
    corners: np.ndarray          # (4,2) px
    T_opt_tag: np.ndarray        # tag in camera optical frame
    reproj_err: float
    dist: float


class ArucoLocalizer:
    def __init__(self, layout_path: str | None = None, dictionary: str = "DICT_4X4_50", size_m: float = 0.10):
        self.tags: dict[int, np.ndarray] = {}
        self.sizes: dict[int, float] = {}
        if layout_path:
            with open(layout_path) as f:
                cfg = json.load(f)
            dictionary = cfg.get("dictionary", dictionary)
            size_m = float(cfg.get("size_m", size_m))
            for k, v in cfg.get("tags", {}).items():
                if k.startswith("_"):
                    continue
                x, y, z, yaw_deg = v[:4]
                roll = math.radians(v[5]) if len(v) > 5 else 0.0
                spin = math.radians(v[6]) if len(v) > 6 and v[6] is not None else 0.0
                self.tags[int(k)] = T(rpy_to_R(roll, 0, math.radians(yaw_deg)) @ rpy_to_R(0, 0, spin), (x, y, z))
                if len(v) > 4 and v[4] is not None:
                    self.sizes[int(k)] = float(v[4])
        self.size = size_m
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, params)

    def obj(self, tag_id: int) -> np.ndarray:
        s = self.sizes.get(tag_id, self.size) / 2
        return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)  # OpenCV corner order

    def detect(self, rgb: np.ndarray, intr) -> list[TagSighting]:
        fx, fy, cx, cy = intr
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        for c, i in zip(corners, ids.flatten()):
            pts = c.reshape(4, 2).astype(np.float32)
            obj = self.obj(int(i))
            # IPPE gives two mirror solutions; for small or far tags the wrong one often has the lower
            # reprojection error. The robot is upright and we know each tag's tilt from vertical
            # (flat = 0, upright = 90 deg), so keep the solution whose tag normal has that tilt in the
            # torso frame. Unknown ids are assumed flat.
            Tw = self.tags.get(int(i))
            tilt_exp = math.acos(np.clip(Tw[2, 2], -1, 1)) if Tw is not None else 0.0
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, pts, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not n:
                continue
            best = None
            for rvec, tvec, e in zip(rvecs, tvecs, np.ravel(errs)):
                R, _ = cv2.Rodrigues(rvec)
                T_opt_tag = T(R, tvec.flatten())
                up = (T_TORSO_OPT @ T_opt_tag)[2, 2]  # torso-frame z of the tag normal
                dev = abs(math.acos(np.clip(up, -1, 1)) - tilt_exp)
                if best is None or dev < best[0]:
                    best = (dev, T_opt_tag, float(e))
            dev, T_opt_tag, err = best
            if dev > math.radians(MAX_TILT_DEG):
                continue  # neither solution matches the tag's known tilt: bad detection
            out.append(TagSighting(int(i), pts, T_opt_tag, err, float(np.linalg.norm(T_opt_tag[:3, 3]))))
        return out

    def torso_in_world(self, sightings: list[TagSighting]):
        """Weighted 2D pose (x, y, yaw) of the torso in the world frame from all known tags seen, or None."""
        xs, ys, cs, ss, ws = [], [], [], [], []
        for s in sightings:
            if s.id not in self.tags or s.reproj_err > 3.0:
                continue
            T_world_torso = self.tags[s.id] @ inv(T_TORSO_OPT @ s.T_opt_tag)
            x, y, yaw = pose2d(T_world_torso)
            w = 1.0 / (0.3 + s.dist) ** 2
            xs.append(x); ys.append(y); cs.append(math.cos(yaw)); ss.append(math.sin(yaw)); ws.append(w)
        if not ws:
            return None
        w = np.array(ws) / sum(ws)
        return float(w @ xs), float(w @ ys), math.atan2(w @ ss, w @ cs)

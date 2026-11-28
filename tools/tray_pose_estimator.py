#!/usr/bin/env python3
"""Self-critical, tray-anchored reverse-transform slab pose estimator for GM461-E1.

Auto-detects the bright white timber tray's 4 outer top-rim corners directly from RGB
images (adapting automatically to camera bumps and standing/kneeling viewpoints, with
calibrated preset fallback if heavily occluded), computes T_cam->tray, warps into the
exact metric tray frame (1.310 m x 0.6175 m outer, 1.210 m x 0.5175 m inner cavity),
estimates (along_cm, across_cm, yaw_deg, confidence, seated) via robust occlusion-
tolerant segmentation + trimmed/IRLS PCA, quantifies z=+11.6 cm height parallax, and
classifies cleanly seated batts vs near-rail bulges / crooked jams (booth_29, booth_31).

Usage:
    .venv/bin/python tools/tray_pose_estimator.py --validate-all /Users/derckprinzhorn/gm461_recordings
    .venv/bin/python tools/tray_pose_estimator.py \
        --write-pose deployment/logs/slab_pose.json \
        --rrd /Users/derckprinzhorn/gm461_recordings/2026-11-28_17-06-18_booth_21/recording.rrd \
        --frame -1
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import rerun_bindings as rb

# ---------------------------------------------------------------------------
# Physical tray & batt constants (metres)
# ---------------------------------------------------------------------------
TRAY_OUTER_ALONG = 1.310
TRAY_OUTER_ACROSS = 0.6175
TRAY_HALF_ALONG = TRAY_OUTER_ALONG / 2.0        # 0.655 m
TRAY_HALF_ACROSS = TRAY_OUTER_ACROSS / 2.0      # 0.30875 m

CAVITY_INNER_ALONG = 1.210
CAVITY_INNER_ACROSS = 0.5175
CAVITY_HALF_ALONG = CAVITY_INNER_ALONG / 2.0    # 0.605 m
CAVITY_HALF_ACROSS = CAVITY_INNER_ACROSS / 2.0  # 0.25875 m

RIM_WIDTH = 0.050                               # 5.0 cm timber rim on all 4 sides
BATT_THICKNESS_M = 0.116                        # 11.6 cm batt height above rim when unseated

# Ordered corners: (near-left, near-right, far-right, far-left)
# +along = robot's RIGHT (down in image), +across = AWAY from robot (right in image)
TRAY_WORLD_CORNERS = np.array([
    [-TRAY_HALF_ALONG, -TRAY_HALF_ACROSS],
    [+TRAY_HALF_ALONG, -TRAY_HALF_ACROSS],
    [+TRAY_HALF_ALONG, +TRAY_HALF_ACROSS],
    [-TRAY_HALF_ALONG, +TRAY_HALF_ACROSS],
], dtype=np.float64)

# Default GM461-E1 Texture (1280x960 RGB) intrinsics from calib.json
DEFAULT_K_RGB = np.array([
    [803.1241812690522, 0.0, 660.3226718763807],
    [0.0, 803.00119722369, 525.913600323754],
    [0.0, 0.0, 1.0],
], dtype=np.float64)

# Calibrated fallback presets (only used when auto-detection is occluded/overexposed)
TRAY_PRESET_STANDING = np.array([
    [602.0, 272.0],
    [628.0, 608.0],
    [1035.0, 570.0],
    [820.0, 260.0],
], dtype=np.float64)

TRAY_PRESET_KNEELING = np.array([
    [602.0, 360.0],
    [628.0, 795.0],
    [1115.0, 748.0],
    [840.0, 355.0],
], dtype=np.float64)

# Bird's-eye metric canvas: along in [-0.90, +0.90] m (360 px), across in [-0.60, +0.60] m (240 px)
BEV_SCALE = 200.0  # px per metre (5 mm/px)
BEV_ALONG_MIN, BEV_ALONG_MAX = -0.90, 0.90
BEV_ACROSS_MIN, BEV_ACROSS_MAX = -0.60, 0.60
BEV_W = int(round((BEV_ACROSS_MAX - BEV_ACROSS_MIN) * BEV_SCALE))  # 240 (x = across)
BEV_H = int(round((BEV_ALONG_MAX - BEV_ALONG_MIN) * BEV_SCALE))    # 360 (y = along)

# Dataset curation metadata (matches tools/extract_human_demos.py)
SKIP_TAKES = {
    "2026-11-28_16-47-58_demo1": "setup_walk_in",
    "2026-11-28_16-53-20_booth_01": "static_reference_no_human",
    "2026-11-28_17-04-56_booth_19": "aborted_9frame_clip",
}
FAILURE_TAKES = {
    "2026-11-28_17-12-41_booth_29": "un_squared_near_rail_bulge",
    "2026-11-28_17-15-03_booth_31": "crooked_drop_near_rail_jam",
}
TRIM_END_FRAME = {
    "2026-11-28_16-56-06_booth_05": 31,  # seated at f30, lifted back out after f31
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class TrayDetection:
    corners: np.ndarray          # (4, 2) float64: [near-left, near-right, far-right, far-left]
    method: str                  # "auto" | "auto_geom_bot" | "preset_standing" | "preset_kneeling" | "overexposed"
    confidence: float            # 0..1
    metric_err: float            # |log(||r1||/||r2||)| + 2*|cos(r1,r2)|
    aspect_ratio: float          # ||r1|| / ||r2|| (ideal = 1.0)
    ortho_cos: float             # |cos(r1, r2)| (ideal = 0.0)
    cam_in_tray: np.ndarray      # (3,) [along, across, z] in metres
    parallax_cm: tuple[float, float]  # (d_along_cm, d_across_cm) for z = +11.6 cm at center


@dataclass
class SlabPoseEstimate:
    along_cm: float
    across_cm: float
    yaw_deg: float
    confidence: float
    seated: bool
    t: float
    seat_reason: str = ""
    cavity_fill: float = 0.0
    spill_ratio: float = 0.0
    rim_white_min: float = 0.0
    rim_white_sides: dict[str, float] = field(default_factory=dict)
    rim_batt_max: float = 0.0
    rim_batt_sides: dict[str, float] = field(default_factory=dict)
    tray: TrayDetection | None = None
    n_batt_px: int = 0

    def to_pose_json(self) -> dict[str, Any]:
        return {
            "along_cm": round(float(self.along_cm), 2),
            "across_cm": round(float(self.across_cm), 2),
            "yaw_deg": round(float(self.yaw_deg), 2),
            "confidence": round(float(self.confidence), 3),
            "seated": bool(self.seated),
            "t": round(float(self.t), 3),
        }


# ---------------------------------------------------------------------------
# Homography & camera geometry helpers
# ---------------------------------------------------------------------------
def _wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def solve_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Solve 3x3 homography H mapping src_pts (N,2) -> dst_pts (N,2) via normalized DLT."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    A = np.empty((2 * len(src), 9), dtype=np.float64)
    for k, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        A[2 * k] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]
        A[2 * k + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def decompose_tray_camera_pose(
    corners: np.ndarray,
    K: np.ndarray = DEFAULT_K_RGB,
) -> tuple[float, float, float, np.ndarray, tuple[float, float]]:
    """Decompose H_world->img using K to get metric consistency, cam_in_tray (m), and z=+11.6cm parallax."""
    H = solve_homography(TRAY_WORLD_CORNERS, corners)
    M = np.linalg.inv(K) @ H
    r1_raw, r2_raw, t_raw = M[:, 0], M[:, 1], M[:, 2]
    n1 = float(np.linalg.norm(r1_raw))
    n2 = float(np.linalg.norm(r2_raw))
    if n1 < 1e-9 or n2 < 1e-9:
        return 1e9, 0.0, 1.0, np.zeros(3), (0.0, 0.0)
    ratio = n1 / n2
    ortho_cos = abs(float(np.dot(r1_raw, r2_raw) / (n1 * n2)))
    metric_err = abs(math.log(max(ratio, 1e-6))) + 2.0 * ortho_cos

    lam = 0.5 * (n1 + n2)
    if t_raw[2] < 0.0:
        lam = -lam
    r1 = r1_raw / lam
    r2 = r2_raw / lam
    t = t_raw / lam
    r3 = np.cross(r1, r2)
    R = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    cam_in_tray = -R.T @ t
    # Ensure cam_in_tray[2] > 0 (camera is above the rim plane)
    if cam_in_tray[2] < 0:
        cam_in_tray[2] = -cam_in_tray[2]

    # Exact parallax shift when projecting a point at (0, 0, +BATT_THICKNESS_M) onto z=0
    cz = max(float(cam_in_tray[2]), BATT_THICKNESS_M + 0.05)
    scale = -BATT_THICKNESS_M / (cz - BATT_THICKNESS_M)
    d_along_cm = scale * float(cam_in_tray[0]) * 100.0
    d_across_cm = scale * float(cam_in_tray[1]) * 100.0
    return metric_err, ratio, ortho_cos, cam_in_tray, (d_along_cm, d_across_cm)


def _world_to_bev_px(along_m: float, across_m: float) -> tuple[float, float]:
    return (across_m - BEV_ACROSS_MIN) * BEV_SCALE, (along_m - BEV_ALONG_MIN) * BEV_SCALE


def warp_to_bev(rgb: np.ndarray, img_corners: np.ndarray) -> np.ndarray:
    """Warp RGB image (H, W, 3) into metric BEV canvas (BEV_H, BEV_W, 3) via bilinear sampling."""
    H_img, W_img, _ = rgb.shape
    bev_corners = np.array([_world_to_bev_px(a, c) for a, c in TRAY_WORLD_CORNERS], dtype=np.float64)
    H_bev_to_img = solve_homography(bev_corners, img_corners)
    xs, ys = np.meshgrid(np.arange(BEV_W, dtype=np.float64), np.arange(BEV_H, dtype=np.float64))
    ones = np.ones_like(xs)
    pts = np.stack([xs, ys, ones], axis=-1) @ H_bev_to_img.T
    u = np.clip(pts[..., 0] / pts[..., 2], 0.0, W_img - 1.001)
    v = np.clip(pts[..., 1] / pts[..., 2], 0.0, H_img - 1.001)

    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)
    du = (u - u0)[..., None]
    dv = (v - v0)[..., None]

    c00 = rgb[v0, u0].astype(np.float32)
    c10 = rgb[v0, u0 + 1].astype(np.float32)
    c01 = rgb[v0 + 1, u0].astype(np.float32)
    c11 = rgb[v0 + 1, u0 + 1].astype(np.float32)
    bev = (
        c00 * (1.0 - du) * (1.0 - dv)
        + c10 * du * (1.0 - dv)
        + c01 * (1.0 - du) * dv
        + c11 * du * dv
    )
    return np.clip(bev, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Auto-detection of the 4 outer top-rim corners (T_cam->tray)
# ---------------------------------------------------------------------------
def _ransac_line_constrained(
    pts: np.ndarray,
    thresh: float,
    slope_mode: str,
    slope_range: tuple[float, float],
    n_iter: int = 350,
    seed: int = 42,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Fit line a*u + b*v + c = 0 (a^2+b^2=1) with slope constraint.

    slope_mode == 'du_dv': constrains du/dv in slope_range (for near/far vertical-ish rails).
    slope_mode == 'dv_du': constrains dv/du in slope_range (for top/bottom horizontal-ish rails).
    """
    n = len(pts)
    if n < 4:
        return None, np.zeros(n, dtype=bool)
    rng = np.random.default_rng(seed)
    lo, hi = slope_range
    best_inl = None
    best_cnt = -1

    for _ in range(n_iter):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        p1, p2 = pts[i], pts[j]
        du, dv = p2[0] - p1[0], p2[1] - p1[1]
        if slope_mode == "du_dv":
            if abs(dv) < 12.0:
                continue
            s = du / dv
        else:
            if abs(du) < 12.0:
                continue
            s = dv / du
        if not (lo <= s <= hi):
            continue
        norm = math.hypot(du, dv)
        a, b = -dv / norm, du / norm
        c = -(a * p1[0] + b * p1[1])
        dist = np.abs(a * pts[:, 0] + b * pts[:, 1] + c)
        inl = dist < thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl

    if best_inl is None or best_cnt < 4:
        return None, np.zeros(n, dtype=bool)

    in_pts = pts[best_inl]
    mean = in_pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(in_pts - mean)
    normal = Vt[-1]
    a, b = float(normal[0]), float(normal[1])
    norm = math.hypot(a, b)
    a, b = a / norm, b / norm
    c = -(a * float(mean[0]) + b * float(mean[1]))
    # Recompute final inliers
    dist = np.abs(a * pts[:, 0] + b * pts[:, 1] + c)
    return np.array([a, b, c], dtype=np.float64), dist < thresh


def _intersect_lines(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return np.array([p[0] / p[2], p[1] / p[2]], dtype=np.float64)


def _is_valid_tray_quad(corners: np.ndarray, W: int, H: int) -> bool:
    if corners is None or corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
        return False
    if (corners[:, 0] < 350).any() or (corners[:, 0] > W - 10).any():
        return False
    if (corners[:, 1] < 120).any() or (corners[:, 1] > H - 10).any():
        return False
    # Check convexity (consistent cross product sign)
    edges = np.roll(corners, -1, axis=0) - corners
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if not (np.all(cross > 0) or np.all(cross < 0)):
        return False
    # Check reasonable tray dimensions in image
    l_near = float(np.linalg.norm(corners[1] - corners[0]))
    l_far = float(np.linalg.norm(corners[2] - corners[3]))
    l_top = float(np.linalg.norm(corners[3] - corners[0]))
    l_bot = float(np.linalg.norm(corners[2] - corners[1]))
    if not (220 <= l_near <= 600 and 240 <= l_far <= 650):
        return False
    if not (160 <= l_top <= 420 and 280 <= l_bot <= 650):
        return False
    if l_bot <= l_top * 1.15:  # perspective foreshortening: bottom end must be wider than top end
        return False
    return True


def _score_preset_white_rim(rgb: np.ndarray, corners: np.ndarray) -> float:
    """Score how well a candidate quad's 4 rim strips align with bright white timber."""
    bev = warp_to_bev(rgb, corners)
    r = bev[..., 0].astype(np.float32)
    g = bev[..., 1].astype(np.float32)
    b = bev[..., 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    white = (lum > 152.0) & (chroma < 56.0)
    # Rim mask: outer minus inner cavity
    yy, xx = np.mgrid[0:BEV_H, 0:BEV_W]
    along = BEV_ALONG_MIN + yy / BEV_SCALE
    across = BEV_ACROSS_MIN + xx / BEV_SCALE
    outer = (np.abs(along) <= TRAY_HALF_ALONG) & (np.abs(across) <= TRAY_HALF_ACROSS)
    inner = (np.abs(along) <= CAVITY_HALF_ALONG) & (np.abs(across) <= CAVITY_HALF_ACROSS)
    rim = outer & (~inner)
    # Just outside outer boundary should be darker than the rim
    halo = (
        (np.abs(along) <= TRAY_HALF_ALONG + 0.04)
        & (np.abs(across) <= TRAY_HALF_ACROSS + 0.04)
        & (~outer)
    )
    return float(white[rim].mean() - 0.5 * white[halo].mean())


def detect_tray_corners(
    rgb: np.ndarray,
    K: np.ndarray = DEFAULT_K_RGB,
    allow_preset_fallback: bool = True,
) -> TrayDetection:
    """Auto-detect the 4 outer top-rim corners of the white timber tray directly from RGB."""
    H, W, _ = rgb.shape
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    # 0) Auto-exposure blowout guard (common on frame 0 of GM461-E1 recordings)
    sat_frac = float((lum > 240.0).mean())
    if sat_frac > 0.15:
        me, ar, oc, cam, par = decompose_tray_camera_pose(TRAY_PRESET_KNEELING, K)
        return TrayDetection(
            corners=TRAY_PRESET_KNEELING.copy(),
            method="overexposed",
            confidence=0.0,
            metric_err=me,
            aspect_ratio=ar,
            ortho_cos=oc,
            cam_in_tray=cam,
            parallax_cm=par,
        )

    # Bright pale-wood top-rim mask
    white = (lum > 158.0) & (r > 160.0) & (g > 150.0) & (b > 130.0) & (chroma < 55.0)

    def _fallback() -> TrayDetection:
        s_stand = _score_preset_white_rim(rgb, TRAY_PRESET_STANDING)
        s_kneel = _score_preset_white_rim(rgb, TRAY_PRESET_KNEELING)
        if s_kneel >= s_stand:
            c, m = TRAY_PRESET_KNEELING.copy(), "preset_kneeling"
        else:
            c, m = TRAY_PRESET_STANDING.copy(), "preset_standing"
        me, ar, oc, cam, par = decompose_tray_camera_pose(c, K)
        return TrayDetection(
            corners=c,
            method=m,
            confidence=0.45,
            metric_err=me,
            aspect_ratio=ar,
            ortho_cos=oc,
            cam_in_tray=cam,
            parallax_cm=par,
        )

    # 1) Far outer edge (+across, right side of tray): rightmost white pixel per row
    far_pts = []
    for v in range(210, 840, 2):
        row_w = white[v, 750:1200]
        xs = np.nonzero(row_w)[0]
        if len(xs) >= 5:
            u_right = 750 + int(xs[-1])
            if u_right + 14 < W and lum[v, u_right + 4 : u_right + 15].mean() < 130.0:
                if white[v, max(0, u_right - 8) : u_right + 1].mean() >= 0.5:
                    far_pts.append([u_right, v])
    if len(far_pts) < 20:
        return _fallback() if allow_preset_fallback else _fallback()
    far_pts_arr = np.asarray(far_pts, dtype=np.float64)

    # Keep points up to the rightmost peak (far-right corner) so the lower vertical face doesn't pollute
    idx_rmax = int(np.argmax(far_pts_arr[:, 0]))
    v_rmax = float(far_pts_arr[idx_rmax, 1])
    far_rail_cand = far_pts_arr[far_pts_arr[:, 1] <= v_rmax + 6.0]
    l_far, inl_far = _ransac_line_constrained(
        far_rail_cand, thresh=3.5, slope_mode="du_dv", slope_range=(0.35, 0.85)
    )
    if l_far is None or int(inl_far.sum()) < 25:
        return _fallback()
    far_inl = far_rail_cand[inl_far]
    v_top_est = float(np.percentile(far_inl[:, 1], 2))
    v_bot_est = float(np.percentile(far_inl[:, 1], 99))
    u_fl_est = float(far_inl[np.argmin(far_inl[:, 1]), 0])

    # 2) Top outer edge (-along, top of tray): topmost white pixel with dark background above
    top_pts = []
    v_t0 = max(160, int(v_top_est) - 22)
    v_t1 = min(H - 1, int(v_top_est) + 28)
    for u in range(560, int(u_fl_est) - 4, 3):
        col_w = white[v_t0:v_t1, u]
        ys = np.nonzero(col_w)[0]
        if len(ys) >= 3:
            v_top = v_t0 + int(ys[0])
            if (
                v_top >= 14
                and v_top + 4 < H
                and white[v_top : v_top + 4, u].mean() >= 0.75
                and lum[v_top - 10 : v_top - 2, u].mean() < 138.0
            ):
                top_pts.append([u, v_top])
    top_pts_arr = np.asarray(top_pts, dtype=np.float64) if top_pts else np.empty((0, 2))
    l_top, inl_top = _ransac_line_constrained(
        top_pts_arr, thresh=3.5, slope_mode="dv_du", slope_range=(-0.085, 0.025)
    )
    if l_top is None or int(inl_top.sum()) < 8:
        return _fallback()

    # 3) Near outer edge (-across, left side of tray): sharp dark->white edge
    near_pts = []
    v_n0 = max(180, int(v_top_est) + 12)
    v_n1 = min(H - 10, max(int(v_bot_est) + 60, int(v_top_est) + 460))
    for v in range(v_n0, v_n1, 3):
        for u in range(545, 700):
            if white[v, u] and white[v, u : u + 6].mean() > 0.75 and lum[v, u - 12 : u - 2].mean() < 142.0:
                near_pts.append([u, v])
                break
    near_pts_arr = np.asarray(near_pts, dtype=np.float64) if near_pts else np.empty((0, 2))
    l_near, inl_near = _ransac_line_constrained(
        near_pts_arr, thresh=4.0, slope_mode="du_dv", slope_range=(-0.06, 0.16)
    )
    if l_near is None or int(inl_near.sum()) < 12:
        return _fallback()

    c_nl = _intersect_lines(l_near, l_top)
    c_fl = _intersect_lines(l_far, l_top)
    if c_nl is None or c_fl is None:
        return _fallback()

    # 4) Bottom outer edge (+along): joint crease-contrast + metric-rectangle search along l_far
    # Parameterize bottom line by v_fr (along l_far) and slope s = dv/du in [-0.14, -0.05]
    # First find projective-geometry-consistent v_fr range so occluded bottom rails (booth_29) still lock on!
    def _u_on_line(line: np.ndarray, v_val: float) -> float:
        return -(line[1] * v_val + line[2]) / line[0]

    v_fr_min = max(int(c_fl[1]) + 240, int(v_top_est) + 240)
    v_fr_max = min(H - 60, int(c_fl[1]) + 460)
    # Coarse geometric prior: find (v_fr_geom, s_geom) minimizing metric_err
    best_geom_err = 1e9
    v_fr_geom = v_bot_est
    s_geom = -0.095
    for v_fr in range(v_fr_min, v_fr_max + 1, 8):
        u_fr = _u_on_line(l_far, float(v_fr))
        if not (850 <= u_fr <= W - 20):
            continue
        for s in np.linspace(-0.135, -0.065, 15):
            l_cand = np.array([s, -1.0, v_fr - s * u_fr], dtype=np.float64)
            c_nr = _intersect_lines(l_near, l_cand)
            if c_nr is None:
                continue
            cand_quad = np.array([c_nl, c_nr, [u_fr, v_fr], c_fl], dtype=np.float64)
            if not _is_valid_tray_quad(cand_quad, W, H):
                continue
            me, _, _, _, _ = decompose_tray_camera_pose(cand_quad, K)
            if me < best_geom_err:
                best_geom_err = me
                v_fr_geom = float(v_fr)
                s_geom = float(s)

    # Fine visual + geometric search around BOTH v_bot_est (if close to geometric prior) and v_fr_geom
    v_centers = [v_fr_geom]
    if abs(v_bot_est - v_fr_geom) <= 45.0:
        v_centers.append(v_bot_est)
    v_lo = int(max(v_fr_min, min(v_centers) - 24))
    v_hi = int(min(v_fr_max, max(v_centers) + 24))

    best_score = -1e9
    best_quad = None
    best_w_above = 0.0
    for v_fr in range(v_lo, v_hi + 1, 3):
        u_fr = _u_on_line(l_far, float(v_fr))
        if not (850 <= u_fr <= W - 15):
            continue
        for s in np.linspace(-0.135, -0.060, 26):
            l_cand = np.array([s, -1.0, v_fr - s * u_fr], dtype=np.float64)
            c_nr = _intersect_lines(l_near, l_cand)
            if c_nr is None:
                continue
            cand_quad = np.array([c_nl, c_nr, [u_fr, v_fr], c_fl], dtype=np.float64)
            if not _is_valid_tray_quad(cand_quad, W, H):
                continue
            me, _, _, _, _ = decompose_tray_camera_pose(cand_quad, K)
            if me > 0.28:
                continue
            u_lo_s = int(max(550, c_nr[0] + 15))
            u_hi_s = int(min(W - 15, u_fr - 15))
            if u_hi_s - u_lo_s < 160:
                continue
            us = np.arange(u_lo_s, u_hi_s, 4)
            vs = np.round(v_fr + s * (us - u_fr)).astype(np.int32)
            if vs.min() < 15 or vs.max() >= H - 15:
                continue
            above = np.mean([lum[vs - k, us] for k in (3, 6, 9)], axis=0)
            below = np.mean([lum[vs + k, us] for k in (3, 6, 9)], axis=0)
            w_above = float(np.mean([white[vs - k, us] for k in (3, 6, 9)]))
            # Crease contrast + white top-rim support - geometric penalty
            crease = float(np.median(above - below))
            score = crease + 35.0 * w_above - 60.0 * me
            if score > best_score:
                best_score = score
                best_quad = cand_quad
                best_w_above = w_above

    if best_quad is None:
        return _fallback()

    me, ar, oc, cam, par = decompose_tray_camera_pose(best_quad, K)
    rim_align = _score_preset_white_rim(rgb, best_quad)
    if me > 0.16 or rim_align < 0.35:
        return _fallback()

    method = "auto" if best_w_above >= 0.35 else "auto_geom_bot"
    conf = float(np.clip(1.0 - 1.8 * me, 0.55, 0.99))
    if method == "auto_geom_bot":
        conf *= 0.90
    return TrayDetection(
        corners=best_quad,
        method=method,
        confidence=conf,
        metric_err=me,
        aspect_ratio=ar,
        ortho_cos=oc,
        cam_in_tray=cam,
        parallax_cm=par,
    )


# ---------------------------------------------------------------------------
# Reverse transform T_tray->batt: robust pose + seated/failure classifier
# ---------------------------------------------------------------------------
def _connected_to_seed(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Fast 4-connected flood fill on a 2x downsampled grid with 1-px morphological opening
    on the rim-crossing region so 1-2 px pinholes in the distant top white rim never leak
    into the background floor/spare batt, while real 15+ cm bulges pass right through."""
    m2 = mask[::2, ::2].copy()
    # 1-px erosion on 2x grid (1 cm) breaks thin pinhole bridges across the white rim
    eroded = m2.copy()
    eroded[1:-1, 1:-1] = (
        m2[1:-1, 1:-1] & m2[:-2, 1:-1] & m2[2:, 1:-1] & m2[1:-1, :-2] & m2[1:-1, 2:]
    )
    eroded[0, :] = False
    eroded[-1, :] = False
    eroded[:, 0] = False
    eroded[:, -1] = False

    s2 = (seed[::2, ::2]) & eroded
    if not s2.any():
        s2 = (seed[::2, ::2]) & m2
        eroded = m2
    if not s2.any():
        return mask

    cur = s2.copy()
    for _ in range(220):
        nxt = cur.copy()
        nxt[1:, :] |= cur[:-1, :]
        nxt[:-1, :] |= cur[1:, :]
        nxt[:, 1:] |= cur[:, :-1]
        nxt[:, :-1] |= cur[:, 1:]
        nxt &= eroded
        if np.array_equal(nxt, cur):
            break
        cur = nxt

    # Dilate back by 1 px on 2x grid (completing morphological opening) & intersect with original mask
    dil = cur.copy()
    dil[1:, :] |= cur[:-1, :]
    dil[:-1, :] |= cur[1:, :]
    dil[:, 1:] |= cur[:, :-1]
    dil[:, :-1] |= cur[:, 1:]
    full = np.repeat(np.repeat(dil, 2, axis=0), 2, axis=1)
    return mask & full[: mask.shape[0], : mask.shape[1]]


def _segment_batt_and_rim(bev_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (batt_mask, white_rim_mask, hand_mask) on the metric BEV canvas."""
    r = bev_rgb[..., 0].astype(np.float32)
    g = bev_rgb[..., 1].astype(np.float32)
    b = bev_rgb[..., 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    # Human hands / gloves / jeans masks (tightened so golden mineral wool highlights aren't masked)
    pink_glove = (r > 128.0) & (r - g > 36.0) & (b > 60.0) & (r - b > 18.0)
    skin = (
        (r > 148.0) & (g > 90.0) & (b > 75.0)
        & (r - g > 24.0) & (r - g < 65.0)
        & (r - b > 30.0)
        & (g - b < 26.0)
        & (r < 245.0)
    )
    blue_jeans = (b > r + 8.0) & (b > 70.0)
    hand_mask = pink_glove | skin

    # Bright pale-wood white timber rim
    white_rim = (lum > 152.0) & (r > 152.0) & (g > 144.0) & (b > 125.0) & (chroma < 56.0) & (~hand_mask)

    # Reddish-orange terracotta floor tiles: strong R-G relative to G-B
    terracotta = (r - g > 36.0) | ((r - g > 24.0) & (r - g > 1.35 * np.maximum(g - b, 1.0)))

    # Warm brown/ochre mineral wool batt: R > G > B, medium luminance, not white rim / human / terracotta
    raw_batt = (
        (r > g + 6.0) & (g > b + 7.0) & (r - b > 18.0)
        & (lum > 34.0) & (lum < 192.0)
        & (r < 210.0)
        & (~hand_mask)
        & (~blue_jeans)
        & (~white_rim)
        & (~terracotta)
    )

    # Restrict batt search ROI to the physical tray + overhang envelope
    yy, xx = np.mgrid[0:BEV_H, 0:BEV_W]
    along = BEV_ALONG_MIN + yy / BEV_SCALE
    across = BEV_ACROSS_MIN + xx / BEV_SCALE
    roi = (along >= -0.78) & (along <= 0.80) & (across >= -0.44) & (across <= 0.40)
    raw_batt = raw_batt & roi

    # Seed connected component from inside the tray cavity so disconnected background
    # (floor, OSB board, spare batt separated by the white rim) is cleanly rejected!
    cav_seed = (np.abs(along) <= CAVITY_HALF_ALONG - 0.03) & (np.abs(across) <= CAVITY_HALF_ACROSS - 0.03)
    batt_mask = _connected_to_seed(raw_batt, cav_seed)

    return batt_mask, white_rim, hand_mask


def estimate_pose_from_bev(
    bev_rgb: np.ndarray,
    tray: TrayDetection,
    timestamp: float | None = None,
) -> SlabPoseEstimate:
    """Estimate (along_cm, across_cm, yaw_deg, confidence, seated) on the metric BEV canvas."""
    ts = time.time() if timestamp is None else float(timestamp)
    if tray.method == "overexposed":
        return SlabPoseEstimate(
            along_cm=0.0, across_cm=0.0, yaw_deg=0.0,
            confidence=0.0, seated=False, t=ts,
            seat_reason="overexposed_frame", tray=tray,
        )

    batt_mask, white_rim, hand_mask = _segment_batt_and_rim(bev_rgb)
    ys, xs = np.nonzero(batt_mask)
    n_px = len(xs)
    if n_px < 500:
        return SlabPoseEstimate(
            along_cm=0.0, across_cm=0.0, yaw_deg=0.0,
            confidence=0.05, seated=False, t=ts,
            seat_reason="no_batt_detected", tray=tray, n_batt_px=n_px,
        )

    along_pts = BEV_ALONG_MIN + ys.astype(np.float64) / BEV_SCALE
    across_pts = BEV_ACROSS_MIN + xs.astype(np.float64) / BEV_SCALE

    # Step 1: Initial robust center (median) and trimmed PCA
    a_c = float(np.median(along_pts))
    c_c = float(np.median(across_pts))

    yaw_rad = 0.0
    for it in range(2):
        da = along_pts - a_c
        dc = across_pts - c_c
        if it == 0:
            w = np.ones_like(da)
        else:
            ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
            u_long = da * ca + dc * sa
            u_short = -da * sa + dc * ca
            inlier = (np.abs(u_long) <= 0.68) & (np.abs(u_short) <= 0.34)
            w = inlier.astype(np.float64) if int(inlier.sum()) >= 400 else np.ones_like(da)
        w_sum = float(w.sum())
        c_aa = float(np.sum(w * da * da) / w_sum)
        c_ac = float(np.sum(w * da * dc) / w_sum)
        c_cc = float(np.sum(w * dc * dc) / w_sum)
        cov = np.array([[c_aa, c_ac], [c_ac, c_cc]], dtype=np.float64)
        _, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, 1]
        if principal[0] < 0:
            principal = -principal
        yaw_rad = float(_wrap_rad(math.atan2(principal[1], principal[0])))

    # Step 2: Occlusion-tolerant slice-envelope refinement
    # Human hands/arms enter from the near (-across) side and punch holes in the near edge,
    # biasing raw median/PCA toward +across and -yaw. Fitting the unoccluded outer envelope
    # across 24 along-slices and 16 across-slices recovers unbiased center and yaw!
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    da = along_pts - a_c
    dc = across_pts - c_c
    u_long = da * ca + dc * sa
    u_short = -da * sa + dc * ca
    inlier = (np.abs(u_long) <= 0.72) & (np.abs(u_short) <= 0.36)
    if int(inlier.sum()) >= 800:
        ul = u_long[inlier]
        us = u_short[inlier]
        # Slice along u_long into 24 bins to measure near (min) & far (max) long-edge envelopes
        l_lo, l_hi = float(np.percentile(ul, 2)), float(np.percentile(ul, 98))
        l_edges = np.linspace(l_lo, l_hi, 25)
        far_pts_e = []
        near_pts_e = []
        for k in range(24):
            m = (ul >= l_edges[k]) & (ul < l_edges[k + 1])
            if int(m.sum()) >= 12:
                lc = 0.5 * (l_edges[k] + l_edges[k + 1])
                near_pts_e.append((lc, float(np.percentile(us[m], 4))))
                far_pts_e.append((lc, float(np.percentile(us[m], 96))))
        if len(far_pts_e) >= 8:
            far_arr = np.asarray(far_pts_e, dtype=np.float64)
            near_arr = np.asarray(near_pts_e, dtype=np.float64)
            # Far edge (+across) is on the opposite side from the human -> unoccluded!
            # Use median-slope (Theil-Sen) on the far edge to refine yaw without hand bias.
            slopes = []
            nf = len(far_arr)
            for i in range(nf):
                for j in range(i + 3, nf):
                    dl = far_arr[j, 0] - far_arr[i, 0]
                    if abs(dl) > 0.12:
                        slopes.append((far_arr[j, 1] - far_arr[i, 1]) / dl)
            if slopes:
                dyaw = math.atan(float(np.median(slopes)))
                if abs(math.degrees(dyaw)) < 12.0:
                    yaw_rad = float(_wrap_rad(yaw_rad + dyaw))
                    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
                    u_long = da * ca + dc * sa
                    u_short = -da * sa + dc * ca
                    ul = u_long[inlier]
                    us = u_short[inlier]

            # Recompute unbiased short-axis (across) & long-axis (along) outer envelopes
            near_vals = []
            far_vals = []
            for k in range(24):
                m = (ul >= l_edges[k]) & (ul < l_edges[k + 1])
                if int(m.sum()) >= 12:
                    near_vals.append(float(np.percentile(us[m], 4)))
                    far_vals.append(float(np.percentile(us[m], 96)))
            s_lo, s_hi = float(np.percentile(us, 2)), float(np.percentile(us, 98))
            s_edges = np.linspace(s_lo, s_hi, 17)
            top_vals = []
            bot_vals = []
            for k in range(16):
                m = (us >= s_edges[k]) & (us < s_edges[k + 1])
                if int(m.sum()) >= 12:
                    top_vals.append(float(np.percentile(ul[m], 4)))
                    bot_vals.append(float(np.percentile(ul[m], 96)))
            if len(near_vals) >= 6 and len(top_vals) >= 4:
                # 15th percentile of near-edge mins ignores hand-occluded slices;
                # 85th percentile of far-edge maxes ignores shadow gaps.
                s_near = float(np.percentile(near_vals, 15))
                s_far = float(np.percentile(far_vals, 85))
                l_top_e = float(np.percentile(top_vals, 15))
                l_bot_e = float(np.percentile(bot_vals, 85))
                dl_shift = 0.5 * (l_top_e + l_bot_e)
                ds_shift = 0.5 * (s_near + s_far)
                a_c = a_c + dl_shift * ca - ds_shift * sa
                c_c = c_c + dl_shift * sa + ds_shift * ca

    along_cm = a_c * 100.0
    across_cm = c_c * 100.0
    yaw_deg = math.degrees(yaw_rad)

    # -----------------------------------------------------------------------
    # Seated vs Bulge/Failure Classifier (4-side white timber rim + cavity fill + spill)
    # -----------------------------------------------------------------------
    yy, xx = np.mgrid[0:BEV_H, 0:BEV_W]
    along_grid = BEV_ALONG_MIN + yy / BEV_SCALE
    across_grid = BEV_ACROSS_MIN + xx / BEV_SCALE

    # Inner cavity fill (excluding hand pixels so a hand resting on top doesn't falsely drop fill)
    cav_mask = (np.abs(along_grid) <= CAVITY_HALF_ALONG - 0.015) & (np.abs(across_grid) <= CAVITY_HALF_ACROSS - 0.015)
    cav_unocc = cav_mask & (~hand_mask)
    cavity_fill = float(batt_mask[cav_unocc].mean()) if cav_unocc.sum() > 100 else 0.0

    # Spill ratio: fraction of batt pixels lying outside inner cavity (+1.0 cm tolerance)
    in_cav_tol = (np.abs(along_grid) <= CAVITY_HALF_ALONG + 0.010) & (np.abs(across_grid) <= CAVITY_HALF_ACROSS + 0.010)
    spill_ratio = float((batt_mask & (~in_cav_tol)).sum()) / max(float(n_px), 1.0)
    in_outer = (np.abs(along_grid) <= TRAY_HALF_ALONG + 0.005) & (np.abs(across_grid) <= TRAY_HALF_ACROSS + 0.005)
    outer_spill = float((batt_mask & (~in_outer)).sum()) / max(float(n_px), 1.0)

    # 4 timber rim strips (5.0 cm wide top rim around the inner cavity)
    # Trim 3 cm from corners and exclude hand pixels on the near rail
    rim_strips = {
        "near": (
            (across_grid >= -TRAY_HALF_ACROSS + 0.005) & (across_grid <= -CAVITY_HALF_ACROSS - 0.005)
            & (np.abs(along_grid) <= CAVITY_HALF_ALONG - 0.02)
        ),
        "far": (
            (across_grid >= CAVITY_HALF_ACROSS + 0.005) & (across_grid <= TRAY_HALF_ACROSS - 0.005)
            & (np.abs(along_grid) <= CAVITY_HALF_ALONG - 0.02)
        ),
        "top": (
            (along_grid >= -TRAY_HALF_ALONG + 0.005) & (along_grid <= -CAVITY_HALF_ALONG - 0.005)
            & (np.abs(across_grid) <= CAVITY_HALF_ACROSS - 0.02)
        ),
        "bottom": (
            (along_grid >= CAVITY_HALF_ALONG + 0.005) & (along_grid <= TRAY_HALF_ALONG - 0.005)
            & (np.abs(across_grid) <= CAVITY_HALF_ACROSS - 0.02)
        ),
    }

    rim_white_sides: dict[str, float] = {}
    rim_batt_sides: dict[str, float] = {}
    for side, smask in rim_strips.items():
        unocc = smask & (~hand_mask)
        if unocc.sum() < 20:
            unocc = smask
        rim_white_sides[side] = float(white_rim[unocc].mean())
        rim_batt_sides[side] = float(batt_mask[unocc].mean())

    # The 3 high-resolution rails (near, far, bottom) are never foreshortened to <10 px;
    # the distant top (-along) rail is ~5-7 px tall at standing camera angle so slight top fluff can graze it.
    rim_white_min = min(rim_white_sides["near"], rim_white_sides["far"], rim_white_sides["bottom"])
    rim_batt_max = max(rim_batt_sides["near"], rim_batt_sides["far"], rim_batt_sides["bottom"])

    reasons = []
    if cavity_fill < 0.66:
        reasons.append(f"low_cavity_fill({cavity_fill:.2f})")
    if spill_ratio > 0.14:
        reasons.append(f"high_spill({spill_ratio:.2f})")
    if outer_spill > 0.045:
        reasons.append(f"outer_spill({outer_spill:.2f})")
    if rim_batt_sides["bottom"] > 0.20:
        reasons.append(f"rim_batt_bottom({rim_batt_sides['bottom']:.2f})")
    if rim_batt_sides["near"] > 0.28:
        reasons.append(f"rim_batt_near({rim_batt_sides['near']:.2f})")
    if rim_batt_sides["far"] > 0.42:
        reasons.append(f"rim_batt_far({rim_batt_sides['far']:.2f})")
    if rim_white_sides["bottom"] < 0.50:
        reasons.append(f"rim_dark_bottom({rim_white_sides['bottom']:.2f})")
    if rim_white_sides["near"] < 0.40:
        reasons.append(f"rim_dark_near({rim_white_sides['near']:.2f})")
    if rim_white_sides["far"] < 0.45:
        reasons.append(f"rim_dark_far({rim_white_sides['far']:.2f})")
    if abs(along_cm) > 4.5 or abs(across_cm) > 4.0 or abs(yaw_deg) > 4.5:
        reasons.append(f"pose_off(a={along_cm:+.1f},c={across_cm:+.1f},y={yaw_deg:+.1f})")

    seated = len(reasons) == 0
    seat_reason = "seated" if seated else ";".join(reasons)

    # Overall pose confidence: combines tray detection confidence, batt pixel support, and non-occlusion
    hand_in_cav = float(hand_mask[cav_mask].mean())
    px_score = float(np.clip(n_px / 18000.0, 0.2, 1.0))
    conf = float(np.clip(tray.confidence * px_score * (1.0 - 0.6 * hand_in_cav), 0.10, 0.99))

    return SlabPoseEstimate(
        along_cm=along_cm,
        across_cm=across_cm,
        yaw_deg=yaw_deg,
        confidence=conf,
        seated=seated,
        t=ts,
        seat_reason=seat_reason,
        cavity_fill=cavity_fill,
        spill_ratio=spill_ratio,
        rim_white_min=rim_white_min,
        rim_white_sides=rim_white_sides,
        rim_batt_max=rim_batt_max,
        rim_batt_sides=rim_batt_sides,
        tray=tray,
        n_batt_px=n_px,
    )


def estimate_pose_from_rgb(
    rgb: np.ndarray,
    K: np.ndarray = DEFAULT_K_RGB,
    tray_override: TrayDetection | None = None,
    timestamp: float | None = None,
) -> SlabPoseEstimate:
    """End-to-end single-frame pose estimator: RGB -> auto-tray -> BEV -> slab pose."""
    tray = tray_override if tray_override is not None else detect_tray_corners(rgb, K=K)
    bev = warp_to_bev(rgb, tray.corners)
    return estimate_pose_from_bev(bev, tray, timestamp=timestamp)


# ---------------------------------------------------------------------------
# RRD reading helpers
# ---------------------------------------------------------------------------
def load_rrd_rgb_frames(rrd_path: Path) -> list[bytes]:
    reader = rb.RrdReaderInternal(str(rrd_path))
    jpegs: list[bytes] = []
    for chunk in reader.stream():
        if chunk.entity_path == "/rgb":
            tbl = chunk.to_record_batch()
            for col in tbl.schema.names:
                if "blob" in col:
                    for row in tbl.column(col).to_pylist():
                        if row:
                            blob = row[0] if isinstance(row[0], (list, bytes, bytearray)) else row
                            jpegs.append(bytes(blob))
    return jpegs


def load_calib_K(take_dir: Path) -> np.ndarray:
    calib_path = take_dir / "calib.json"
    if calib_path.exists():
        data = json.loads(calib_path.read_text())
        vals = data.get("sources", {}).get("Texture", {}).get("Intrinsic", {}).get("values")
        if vals and len(vals) == 9:
            return np.asarray(vals, dtype=np.float64).reshape(3, 3)
    return DEFAULT_K_RGB.copy()


def decode_jpeg(blob: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(blob)))


# ---------------------------------------------------------------------------
# Validation across all 29 active GM461-E1 takes
# ---------------------------------------------------------------------------
def validate_all(recordings_dir: Path) -> int:
    take_dirs = sorted([p for p in recordings_dir.iterdir() if p.is_dir() and (p / "recording.rrd").exists()])
    active_dirs = [p for p in take_dirs if p.name not in SKIP_TAKES]

    print(f"=== Tray-Anchored Reverse-Transform Slab Pose Estimator Validation ===")
    print(f"Recordings dir : {recordings_dir}")
    print(f"Active takes   : {len(active_dirs)} (27 seated successes + {len(FAILURE_TAKES)} failure takes; {len(SKIP_TAKES)} skipped)\n")

    seated_finals: list[tuple[str, SlabPoseEstimate]] = []
    failure_finals: list[tuple[str, SlabPoseEstimate]] = []
    initial_unseated: list[tuple[str, SlabPoseEstimate]] = []

    auto_methods: dict[str, int] = {}
    metric_errs: list[float] = []
    parallax_standing: list[tuple[float, float]] = []
    parallax_kneeling: list[tuple[float, float]] = []

    print(
        f"{'Take':10s} {'Role':7s} {'Tray':13s} {'mErr':5s} | "
        f"{'along':>6s} {'across':>6s} {'yaw':>6s} | "
        f"{'fill':>4s} {'spil':>4s} {'rWmn':>4s} {'rBmx':>4s} | {'Seated':6s} Reason"
    )
    print("-" * 110)

    for take_dir in active_dirs:
        name = take_dir.name
        short = name.split("_")[-2] + "_" + name.split("_")[-1]
        is_failure = name in FAILURE_TAKES
        K = load_calib_K(take_dir)
        jpegs = load_rrd_rgb_frames(take_dir / "recording.rrd")
        if len(jpegs) < 3:
            continue

        end_idx = TRIM_END_FRAME.get(name, len(jpegs) - 1)
        end_idx = min(end_idx, len(jpegs) - 1)

        # Find first non-overexposed frame for initial unseated check
        init_idx = 0
        for idx in range(min(5, end_idx)):
            rgb_try = decode_jpeg(jpegs[idx])
            if float((rgb_try.mean(axis=-1) > 240.0).mean()) < 0.15:
                init_idx = idx
                break

        rgb_init = decode_jpeg(jpegs[init_idx])
        rgb_final = decode_jpeg(jpegs[end_idx])

        est_final = estimate_pose_from_rgb(rgb_final, K=K)
        # For initial frame, also run independent single-frame auto-detection
        est_init = estimate_pose_from_rgb(rgb_init, K=K)

        assert est_final.tray is not None
        auto_methods[est_final.tray.method] = auto_methods.get(est_final.tray.method, 0) + 1
        metric_errs.append(est_final.tray.metric_err)
        if est_final.tray.corners[0, 1] < 315.0:
            parallax_standing.append(est_final.tray.parallax_cm)
        else:
            parallax_kneeling.append(est_final.tray.parallax_cm)

        initial_unseated.append((short, est_init))
        if is_failure:
            failure_finals.append((short, est_final))
        else:
            seated_finals.append((short, est_final))

        role = "FAIL" if is_failure else "SEATED"
        flag = "OK" if (est_final.seated == (not is_failure)) else "MISS!"
        print(
            f"{short:10s} {role:7s} {est_final.tray.method:13s} {est_final.tray.metric_err:5.3f} | "
            f"{est_final.along_cm:+6.2f} {est_final.across_cm:+6.2f} {est_final.yaw_deg:+6.2f} | "
            f"{est_final.cavity_fill:4.2f} {est_final.spill_ratio:4.2f} "
            f"{est_final.rim_white_min:4.2f} {est_final.rim_batt_max:4.2f} | "
            f"{str(est_final.seated):5s} {flag:5s} {est_final.seat_reason}"
        )

    # -----------------------------------------------------------------------
    # Quantitative Self-Critical Summary
    # -----------------------------------------------------------------------
    alongs = np.array([e.along_cm for _, e in seated_finals])
    acrosses = np.array([e.across_cm for _, e in seated_finals])
    yaws = np.array([e.yaw_deg for _, e in seated_finals])

    print("\n" + "=" * 78)
    print("1. AUTO-TRAY DETECTION (T_cam->tray)")
    print("=" * 78)
    print(f"  Methods used       : {auto_methods}")
    print(f"  Metric rect error  : mean={np.mean(metric_errs):.3f}, max={np.max(metric_errs):.3f} (0.0 = exact 1.310x0.6175m rectangle)")

    print("\n" + "=" * 78)
    print("2. FINAL POSE ACCURACY ON 27 SEATED TAKES (Ground truth ≈ 0, 0, 0)")
    print("=" * 78)
    print(f"  along_cm  : mean={alongs.mean():+6.2f} cm, std={alongs.std():5.2f} cm, median={np.median(alongs):+6.2f} cm, max|err|={np.max(np.abs(alongs)):5.2f} cm")
    print(f"  across_cm : mean={acrosses.mean():+6.2f} cm, std={acrosses.std():5.2f} cm, median={np.median(acrosses):+6.2f} cm, max|err|={np.max(np.abs(acrosses)):5.2f} cm")
    print(f"  yaw_deg   : mean={yaws.mean():+6.2f} deg, std={yaws.std():5.2f} deg, median={np.median(yaws):+6.2f} deg, max|err|={np.max(np.abs(yaws)):5.2f} deg")
    within_1cm = int(np.sum(np.abs(alongs) <= 1.0))
    within_2cm = int(np.sum(np.abs(alongs) <= 2.0))
    within_2deg = int(np.sum(np.abs(yaws) <= 2.0))
    print(f"  Juell 1.0 cm along cliff : {within_1cm}/{len(alongs)} ({100*within_1cm/len(alongs):.1f}%) within ±1.0 cm; {within_2cm}/{len(alongs)} ({100*within_2cm/len(alongs):.1f}%) within ±2.0 cm")
    print(f"  Ready ±2.0 deg yaw window: {within_2deg}/{len(yaws)} ({100*within_2deg/len(yaws):.1f}%) within ±2.0 deg")

    print("\n" + "=" * 78)
    print("3. SELF-CRITICAL PARALLAX ANALYSIS (z = +11.6 cm unseated vs z = 0 seated)")
    print("=" * 78)
    if parallax_standing:
        ps = np.mean(parallax_standing, axis=0)
        print(f"  Standing camera theoretical shift at z=+11.6cm : d_along={ps[0]:+.2f} cm, d_across={ps[1]:+.2f} cm")
    if parallax_kneeling:
        pk = np.mean(parallax_kneeling, axis=0)
        print(f"  Kneeling camera theoretical shift at z=+11.6cm : d_along={pk[0]:+.2f} cm, d_across={pk[1]:+.2f} cm")
    init_alongs = np.array([e.along_cm for _, e in initial_unseated if e.n_batt_px >= 500])
    init_acrosses = np.array([e.across_cm for _, e in initial_unseated if e.n_batt_px >= 500])
    print(f"  Empirical initial-frame mean (unseated, n={len(init_alongs):2d})  : along={init_alongs.mean():+.2f} cm, across={init_acrosses.mean():+.2f} cm")
    print(f"  Empirical shift (initial - seated)             : d_along={init_alongs.mean()-alongs.mean():+.2f} cm, d_across={init_acrosses.mean()-acrosses.mean():+.2f} cm")
    print("  NOTE: Because GM461-E1 sits ~1.3m off the +along end at 32-38 deg elevation,")
    print("        unseated batts project shifted heavily in -along (~18-22 cm at top face)")
    print("        and +across (~5-7 cm) onto the z=0 rim plane; seated batts sit flush at z≈0.")

    print("\n" + "=" * 78)
    print("4. SEATED vs UNSEATED / FAILURE CLASSIFIER")
    print("=" * 78)
    tp = sum(1 for _, e in seated_finals if e.seated)
    fn = len(seated_finals) - tp
    fp_init = sum(1 for _, e in initial_unseated if e.seated)
    fp_fail = sum(1 for _, e in failure_finals if e.seated)
    fp = fp_init + fp_fail
    tn = (len(initial_unseated) + len(failure_finals)) - fp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print(f"  Positives (27 seated finals)       : TP={tp:2d}, FN={fn:2d}")
    print(f"  Negatives (29 initial unseated)    : TN={len(initial_unseated)-fp_init:2d}, FP={fp_init:2d}")
    print(f"  Negatives ( 2 failures: 29 & 31)   : TN={len(failure_finals)-fp_fail:2d}, FP={fp_fail:2d}")
    print(f"  Precision = {prec:.3f}  |  Recall = {rec:.3f}  |  F1 = {f1:.3f}")
    if fp_init > 0:
        fp_names = [s for s, e in initial_unseated if e.seated]
        print(f"  False positives on initial frames  : {fp_names}")
    if fp_fail > 0:
        fp_names = [s for s, e in failure_finals if e.seated]
        print(f"  False positives on failure takes   : {fp_names}")
    if fn > 0:
        fn_names = [(s, e.seat_reason) for s, e in seated_finals if not e.seated]
        print(f"  False negatives on seated finals   : {fn_names}")

    return 0


def write_pose_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tray-anchored reverse-transform slab pose estimator for GM461-E1.")
    ap.add_argument("--validate-all", type=Path, help="Directory of GM461-E1 recordings to validate across all 29 active takes.")
    ap.add_argument("--write-pose", type=Path, help="Output path for live slab_pose.json (e.g. deployment/logs/slab_pose.json).")
    ap.add_argument("--rrd", type=Path, help="Input .rrd recording path for --write-pose.")
    ap.add_argument("--frame", type=int, default=-1, help="Frame index in --rrd (-1 for last frame).")
    args = ap.parse_args()

    if args.validate_all:
        return validate_all(args.validate_all.expanduser())

    if args.write_pose:
        if not args.rrd:
            ap.error("--write-pose requires --rrd <path>")
        rrd_path = args.rrd.expanduser()
        K = load_calib_K(rrd_path.parent)
        jpegs = load_rrd_rgb_frames(rrd_path)
        if not jpegs:
            raise RuntimeError(f"No /rgb frames found in {rrd_path}")
        idx = args.frame if args.frame >= 0 else len(jpegs) + args.frame
        idx = max(0, min(len(jpegs) - 1, idx))
        rgb = decode_jpeg(jpegs[idx])
        est = estimate_pose_from_rgb(rgb, K=K, timestamp=time.time())
        payload = est.to_pose_json()
        write_pose_atomic(args.write_pose, payload)
        print(f"Wrote {args.write_pose} (frame {idx}/{len(jpegs)-1}, tray={est.tray.method if est.tray else 'none'}, reason={est.seat_reason}):")
        print(json.dumps(payload, indent=2))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

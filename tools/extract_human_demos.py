"""Extract primitive reference motions from GM461-E1 stereo Rerun (.rrd) human demonstrations.

Projects each take's RGB stream onto a metric bird's-eye tray canvas (calibrated from the
static camera's timber tray corners), tracks the insulation batt's (along_cm, across_cm, yaw_deg)
and left/right hand trajectories, segments strokes into physical G1 motion primitives, and writes:
  - assets/reference_motions/human_demos.jsonl     (clean successful takes -> tools/reference_motion.py)
  - assets/reference_motions/human_failures.jsonl  (labeled negative / failure takes)

Usage:
    .venv/bin/python tools/extract_human_demos.py --recordings ~/gm461_recordings \
        --out assets/reference_motions/human_demos.jsonl \
        --failures-out assets/reference_motions/human_failures.jsonl
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rerun_bindings as rb

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import slab_policy as sp  # noqa: E402

HUMAN_SOURCE = "gm461_human_demos_v1"

# Static GM461-E1 1280x960 pixel coordinates of the timber tray's 4 outer top-rim corners:
#   (near-left, near-right, far-right, far-left) in robot-facing tray coordinates
#   where +along is robot's RIGHT (bottom of image) and +across is AWAY from robot (right of image).
# Camera was tilted slightly lower between booth_20 and booth_21 (kneeling G1-height series).
TRAY_IMG_CORNERS_STANDING = np.array([
    [602.0, 272.0],   # near-left:  along = -0.655 m, across = -0.309 m
    [628.0, 608.0],   # near-right: along = +0.655 m, across = -0.309 m
    [1035.0, 570.0],  # far-right:  along = +0.655 m, across = +0.309 m
    [862.0, 258.0],   # far-left:   along = -0.655 m, across = +0.309 m
], dtype=np.float64)

TRAY_IMG_CORNERS_KNEELING = np.array([
    [602.0, 360.0],   # near-left:  along = -0.655 m, across = -0.309 m
    [628.0, 795.0],   # near-right: along = +0.655 m, across = -0.309 m
    [1115.0, 748.0],  # far-right:  along = +0.655 m, across = +0.309 m
    [840.0, 355.0],   # far-left:   along = -0.655 m, across = +0.309 m
], dtype=np.float64)
KNEELING_CAMERA_TAKES = {f"booth_{i:02d}" for i in range(21, 32)}

TRAY_HALF_ALONG = 0.655   # 1.31 m outer length / 2
TRAY_HALF_ACROSS = 0.309  # 0.618 m outer width / 2

TRAY_WORLD_CORNERS = np.array([
    [-TRAY_HALF_ALONG, -TRAY_HALF_ACROSS],
    [+TRAY_HALF_ALONG, -TRAY_HALF_ACROSS],
    [+TRAY_HALF_ALONG, +TRAY_HALF_ACROSS],
    [-TRAY_HALF_ALONG, +TRAY_HALF_ACROSS],
], dtype=np.float64)

# Bird's-eye metric canvas: along in [-0.90, +0.90] m (360 px), across in [-0.60, +0.60] m (240 px) at 5 mm/px
BEV_SCALE = 200.0  # px per metre (5 mm/px)
BEV_ALONG_MIN, BEV_ALONG_MAX = -0.90, 0.90
BEV_ACROSS_MIN, BEV_ACROSS_MAX = -0.60, 0.60
BEV_W = int(round((BEV_ACROSS_MAX - BEV_ACROSS_MIN) * BEV_SCALE))  # 240 (x = across)
BEV_H = int(round((BEV_ALONG_MAX - BEV_ALONG_MIN) * BEV_SCALE))    # 360 (y = along)

# Take curation metadata from visual inspection of all 32 GM461 recordings:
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
KNEELING_TAKES = {f"booth_{i:02d}" for i in range(21, 31)}


def _solve_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Solve 3x3 homography H mapping src_pts (N,2) -> dst_pts (N,2) via DLT SVD."""
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def _world_to_bev_px(along_m: float, across_m: float) -> tuple[float, float]:
    bx = (across_m - BEV_ACROSS_MIN) * BEV_SCALE
    by = (along_m - BEV_ALONG_MIN) * BEV_SCALE
    return bx, by


def _bev_px_to_world(bx: float, by: float) -> tuple[float, float]:
    across_m = BEV_ACROSS_MIN + bx / BEV_SCALE
    along_m = BEV_ALONG_MIN + by / BEV_SCALE
    return along_m, across_m


def _build_bev_sampler(img_corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute bilinear sampling coordinates (u_img, v_img) for every BEV pixel."""
    bev_corners = np.array([_world_to_bev_px(a, c) for a, c in TRAY_WORLD_CORNERS], dtype=np.float64)
    H_bev_to_img = _solve_homography(bev_corners, img_corners)
    xs, ys = np.meshgrid(np.arange(BEV_W, dtype=np.float64), np.arange(BEV_H, dtype=np.float64))
    ones = np.ones_like(xs)
    pts = np.stack([xs, ys, ones], axis=-1) @ H_bev_to_img.T
    u = np.clip(pts[..., 0] / pts[..., 2], 0, 1279).astype(np.int32)
    v = np.clip(pts[..., 1] / pts[..., 2], 0, 959).astype(np.int32)
    return u, v


def _extract_rgb_jpegs(rrd_path: Path) -> list[bytes]:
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


def _detect_batt_pose(bev_rgb: np.ndarray) -> tuple[float, float, float, float]:
    """Estimate batt (along_m, across_m, yaw_rad, cavity_fill) on the metric BEV canvas."""
    r = bev_rgb[..., 0].astype(np.float32)
    g = bev_rgb[..., 1].astype(np.float32)
    b = bev_rgb[..., 2].astype(np.float32)
    lum = 0.3 * r + 0.59 * g + 0.11 * b

    # Warm brown/ochre insulation batt: R > G > B, not bright white timber rim (lum < 185), not dark floor (lum > 45)
    batt_mask = (
        (r > g + 8.0) & (g > b + 8.0) & (r - b > 22.0) &
        (lum > 42.0) & (lum < 188.0) &
        (r < 205.0)
    )
    # Exclude far-left human body region (across < -0.45 m)
    x_min_px = int(((-0.45) - BEV_ACROSS_MIN) * BEV_SCALE)
    batt_mask[:, :x_min_px] = False

    ys, xs = np.nonzero(batt_mask)
    if len(xs) < 400:
        return 0.0, 0.0, 0.0, 0.0

    # Convert pixel coords to tray metres (along_m, across_m)
    along_pts = BEV_ALONG_MIN + ys / BEV_SCALE
    across_pts = BEV_ACROSS_MIN + xs / BEV_SCALE

    # Robust centroid via median (less sensitive to partial hand occlusion)
    along_c = float(np.median(along_pts))
    across_c = float(np.median(across_pts))

    # Principal axis (long 1.21 m axis of batt) -> yaw modulo pi
    da = along_pts - along_c
    dc = across_pts - across_c
    cov = np.array([[np.mean(da * da), np.mean(da * dc)],
                    [np.mean(da * dc), np.mean(dc * dc)]])
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, 1]  # largest eigenvalue
    if principal[0] < 0:
        principal = -principal
    # Yaw = 0 when long axis aligns with +along (principal = [1, 0])
    yaw_rad = float(sp.wrap(math.atan2(principal[1], principal[0])))

    # Cavity fill ratio (inner cavity: along in [-0.60, +0.60], across in [-0.26, +0.26])
    y0, y1 = int((-0.60 - BEV_ALONG_MIN) * BEV_SCALE), int((0.60 - BEV_ALONG_MIN) * BEV_SCALE)
    x0, x1 = int((-0.26 - BEV_ACROSS_MIN) * BEV_SCALE), int((0.26 - BEV_ACROSS_MIN) * BEV_SCALE)
    cavity_fill = float(batt_mask[y0:y1, x0:x1].mean())

    return along_c, across_c, yaw_rad, cavity_fill


def _detect_hands(bev_rgb: np.ndarray, prev_bev: np.ndarray | None) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Detect left (along < 0) and right (along >= 0) hand contact centroids on the BEV canvas."""
    r = bev_rgb[..., 0].astype(np.float32)
    g = bev_rgb[..., 1].astype(np.float32)
    b = bev_rgb[..., 2].astype(np.float32)

    # Pink/red gloves (standing takes) OR skin-tone hands (kneeling takes)
    pink_glove = (r > 130.0) & (r - g > 38.0) & (b > 65.0) & (r - b > 20.0)
    skin = (r > 145.0) & (g > 95.0) & (b > 75.0) & (r - g > 18.0) & (r - g < 65.0) & (g - b > 5.0) & (r < 245.0)

    hand_mask = pink_glove | skin
    if prev_bev is not None:
        motion = np.abs(bev_rgb.astype(np.float32) - prev_bev.astype(np.float32)).mean(axis=-1) > 12.0
        # Keep pink gloves even when briefly stationary; require motion or bright skin inside tray zone
        hand_mask = pink_glove | (skin & motion)

    # Restrict to tray workspace: along in [-0.72, +0.72], across in [-0.45, +0.42]
    y0, y1 = int((-0.72 - BEV_ALONG_MIN) * BEV_SCALE), int((0.72 - BEV_ALONG_MIN) * BEV_SCALE)
    x0, x1 = int((-0.45 - BEV_ACROSS_MIN) * BEV_SCALE), int((0.42 - BEV_ACROSS_MIN) * BEV_SCALE)
    roi = np.zeros_like(hand_mask)
    roi[y0:y1, x0:x1] = hand_mask[y0:y1, x0:x1]

    mid_y = int((0.0 - BEV_ALONG_MIN) * BEV_SCALE)
    left_pt = right_pt = None
    ly, lx = np.nonzero(roi[:mid_y, :])
    if len(lx) >= 25:
        left_pt = _bev_px_to_world(float(np.median(lx)), float(np.median(ly)))
    ry, rx = np.nonzero(roi[mid_y:, :])
    if len(rx) >= 25:
        right_pt = _bev_px_to_world(float(np.median(rx)), float(np.median(ry) + mid_y))
    return left_pt, right_pt


def _encode_front_action(x: float, y: float, dx: float, dy: float, bimanual: bool) -> list[float]:
    """Encode a human sweep (x, y, dx, dy, bimanual) into slab_policy 5-dim front-stance action."""
    sign = 1.0 if x >= 0.0 else -1.0
    a0 = sign * float(np.clip((abs(x) - sp.FRONT_NEAR) / (sp.FRONT_FAR - sp.FRONT_NEAR), 0.0, 1.0))
    nearest, farthest = sp.front_span(x)
    if nearest > farthest:
        a1 = 0.0
    else:
        a1 = float(np.clip(2.0 * (y + sp.HALF_BLOCK - nearest) / max(farthest - nearest, 1e-6) - 1.0, -1.0, 1.0))
    move = np.array([dx, dy], dtype=float)
    norm = float(np.linalg.norm(move))
    if norm > sp.SWEEP:
        move = move * (sp.SWEEP / norm)
    a2 = float(np.clip(move[0] / sp.SWEEP, -1.0, 1.0))
    a3 = float(np.clip(move[1] / sp.SWEEP, -1.0, 1.0))
    a4 = 1.0 if bimanual else -1.0
    return [round(a0, 4), round(a1, 4), round(a2, 4), round(a3, 4), a4]


def _classify_primitive(
    pose_before: tuple[float, float, float],
    pose_after: tuple[float, float, float],
    left_move: tuple[float, float, float, float] | None,
    right_move: tuple[float, float, float, float] | None,
    is_final_segment: bool,
) -> tuple[str, bool, float, float, float, float]:
    """Classify a human manipulation stroke into our G1 primitive vocabulary and return
    (primitive_name, bimanual, start_x, start_y, dx, dy) in slab_policy coordinates.
    """
    a0, c0, yaw0 = pose_before
    a1, c1, yaw1 = pose_after
    da, dc = a1 - a0, c1 - c0
    dyaw_deg = math.degrees(sp.wrap(yaw1 - yaw0))
    bimanual = left_move is not None and right_move is not None

    # Convert tray (along, across) -> slab_policy (x, y): x = along, y = TARGET[1] + across
    def to_sp(pt):
        return float(np.clip(pt[0], -0.45, 0.45)), float(sp.TARGET[1] + np.clip(pt[1], -0.35, 0.35))

    if bimanual:
        lx, ly = to_sp(left_move[:2])
        rx, ry = to_sp(right_move[:2])
        ldx, ldy = left_move[2], left_move[3]
        rdx, rdy = right_move[2], right_move[3]
        span_x = abs(rx - lx)
        # Opposite-direction y motion with yaw rotation -> couple_turn
        if ldy * rdy < -0.0004 or (abs(dyaw_deg) >= 3.5 and abs(ldy - rdy) >= 0.03):
            prim = "couple_turn_cw" if dyaw_deg < 0 else "couple_turn_ccw"
            return prim, True, lx, ly, 0.0, ldy
        # Wide spread flattening at the end of a take
        if is_final_segment and span_x >= 0.28 and math.hypot(da, dc) < 0.04:
            return "flatten_press", True, 0.25, sp.TARGET[1] + c0, 0.0, 0.02
        # Small horizontal motion on nearly aligned slab -> top_taps
        if math.hypot(ldx + rdx, ldy + rdy) * 0.5 < 0.04 and abs(a0) < 0.08 and abs(math.degrees(yaw0)) < 7.0:
            return "top_taps", True, 0.20, sp.TARGET[1] + c0, 0.0, 0.01
        # Pull back from far overhang (across > +1 cm, moving -y)
        if c0 > 0.01 and (dc < -0.015 or (ldy + rdy) < -0.03):
            return "pull_back", True, rx, ry, 0.5 * (ldx + rdx), min(dc, 0.5 * (ldy + rdy))
        # Two-hand squaring push against far wall (near rail -> +y)
        if c0 <= 0.01 and (dc > 0.015 or (ldy + rdy) > 0.03):
            return "square_push", True, 0.25, sp.TARGET[1] + c0 - sp.SLAB[1] - 0.03, 0.0, max(dc, 0.08)
        # Large shift / under-edge scoop lift
        if math.hypot(da, dc) >= 0.05:
            return "scoop_lift_slide", True, rx if a0 >= 0 else lx, ry if a0 >= 0 else ly, da, dc
        return "flatten_press" if is_final_segment else "top_taps", True, 0.22, sp.TARGET[1] + c0, da, dc

    # Single-hand stroke
    m = right_move if right_move is not None else left_move
    if m is not None:
        hx, hy = to_sp(m[:2])
        hdx, hdy = m[2], m[3]
    else:
        hx = 0.22 if a0 >= 0 else -0.22
        hy = sp.TARGET[1] + c0
        hdx, hdy = da, dc

    if abs(dyaw_deg) >= 4.0:
        prim = "couple_turn_cw" if dyaw_deg < 0 else "couple_turn_ccw"
    elif c0 > 0.02 and dc < -0.015:
        prim = "pull_back"
    elif math.hypot(da, dc) >= 0.06:
        prim = "scoop_lift_slide"
    elif is_final_segment:
        prim = "flatten_press"
    else:
        prim = "push_align"
    return prim, False, hx, hy, (hdx if abs(hdx) > 0.01 else da), (hdy if abs(hdy) > 0.01 else dc)


def process_take(
    take_dir: Path,
    u_map: np.ndarray,
    v_map: np.ndarray,
    n_segments: int = 5,
    save_verify_frame: bool = False,
) -> tuple[dict, Image.Image | None]:
    """Extract a structured reference-motion episode from one GM461 recording folder."""
    name = take_dir.name
    short_id = name.split("_")[-2] + "_" + name.split("_")[-1] if "booth_" in name else name
    jpegs = _extract_rgb_jpegs(take_dir / "recording.rrd")
    end_f = TRIM_END_FRAME.get(name, len(jpegs))
    start_f = min(4, max(0, end_f - 1))  # skip f0..f3 auto-exposure flash
    jpegs = jpegs[start_f:end_f]

    poses: list[tuple[float, float, float, float]] = []
    left_pts: list[tuple[float, float] | None] = []
    right_pts: list[tuple[float, float] | None] = []
    prev_bev = None
    verify_im = None

    for idx, blob in enumerate(jpegs):
        arr = np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))
        bev = arr[v_map, u_map]
        pose = _detect_batt_pose(bev)
        lp, rp = _detect_hands(bev, prev_bev)
        poses.append(pose)
        left_pts.append(lp)
        right_pts.append(rp)
        if save_verify_frame and idx == len(jpegs) // 2:
            verify_im = _render_bev_overlay(bev, pose, lp, rp, f"{short_id} f{start_f + idx}")
        prev_bev = bev

    # Smooth poses with a 3-frame median filter to eliminate hand-occlusion spikes
    alongs = np.array([p[0] for p in poses])
    acrosses = np.array([p[1] for p in poses])
    yaws = np.array([p[2] for p in poses])
    fills = np.array([p[3] for p in poses])
    if len(poses) >= 3:
        for arr_1d in (alongs, acrosses, yaws):
            padded = np.pad(arr_1d, 1, mode="edge")
            arr_1d[:] = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=0), axis=0)

    # Split active take into `n_segments` equal-time manipulation strokes
    n_frames = len(poses)
    edges = np.linspace(0, n_frames - 1, n_segments + 1).round().astype(int)
    steps = []
    for seg in range(n_segments):
        i0, i1 = int(edges[seg]), int(edges[seg + 1])
        if i1 <= i0:
            continue
        p0 = (float(alongs[i0]), float(acrosses[i0]), float(yaws[i0]))
        p1 = (float(alongs[i1]), float(acrosses[i1]), float(yaws[i1]))

        l_valid = [pt for pt in left_pts[i0:i1 + 1] if pt is not None]
        r_valid = [pt for pt in right_pts[i0:i1 + 1] if pt is not None]
        l_move = (l_valid[0][0], l_valid[0][1], l_valid[-1][0] - l_valid[0][0], l_valid[-1][1] - l_valid[0][1]) if len(l_valid) >= 2 else None
        r_move = (r_valid[0][0], r_valid[0][1], r_valid[-1][0] - r_valid[0][0], r_valid[-1][1] - r_valid[0][1]) if len(r_valid) >= 2 else None

        prim, bimanual, sx, sy, dx, dy = _classify_primitive(
            p0, p1, l_move, r_move, is_final_segment=(seg == n_segments - 1)
        )
        action = _encode_front_action(sx, sy, dx, dy, bimanual=bimanual)
        steps.append({
            "along_cm": round(p0[0] * 100.0, 2),
            "across_cm": round(p0[1] * 100.0, 2),
            "yaw_deg": round(math.degrees(p0[2]), 2),
            "sweeps_left": round(max(0.0, 1.0 - seg / max(n_segments, 1)), 4),
            "action": action,
            "primitive": prim,
            "bimanual": bimanual,
            "delta_along_cm": round((p1[0] - p0[0]) * 100.0, 2),
            "delta_across_cm": round((p1[1] - p0[1]) * 100.0, 2),
            "delta_yaw_deg": round(math.degrees(sp.wrap(p1[2] - p0[2])), 2),
            "frame_range": [start_f + i0, start_f + i1],
        })

    is_failure = name in FAILURE_TAKES
    record = {
        "episode_id": short_id,
        "take_dir": name,
        "source": HUMAN_SOURCE,
        "posture": "kneeling_g1_height" if short_id in KNEELING_TAKES else "standing",
        "outcome": "failure" if is_failure else "success",
        "failure_mode": FAILURE_TAKES.get(name),
        "frames_used": n_frames,
        "initial_pose": {
            "along_cm": round(float(alongs[0] * 100.0), 2),
            "across_cm": round(float(acrosses[0] * 100.0), 2),
            "yaw_deg": round(math.degrees(float(yaws[0])), 2),
        },
        "final_pose": {
            "along_cm": round(float(alongs[-1] * 100.0), 2),
            "across_cm": round(float(acrosses[-1] * 100.0), 2),
            "yaw_deg": round(math.degrees(float(yaws[-1])), 2),
            "cavity_fill": round(float(fills[-1]), 3),
        },
        "primitive_sequence": [s["primitive"] for s in steps],
        "steps": steps,
    }
    return record, verify_im


def _render_bev_overlay(bev: np.ndarray, pose, lp, rp, title: str) -> Image.Image:
    im = Image.fromarray(bev)
    dr = ImageDraw.Draw(im)
    # Draw tray outer rectangle
    x0, y0 = _world_to_bev_px(-TRAY_HALF_ALONG, -TRAY_HALF_ACROSS)
    x1, y1 = _world_to_bev_px(+TRAY_HALF_ALONG, +TRAY_HALF_ACROSS)
    dr.rectangle([x0, y0, x1, y1], outline=(0, 255, 255), width=2)
    # Draw detected batt center + principal axis
    cx, cy = _world_to_bev_px(pose[0], pose[1])
    dx = 60.0 * math.sin(pose[2])
    dy = 60.0 * math.cos(pose[2])
    dr.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=(255, 255, 0), width=3)
    dr.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(255, 255, 0))
    # Draw left (green) and right (magenta) hands
    if lp is not None:
        lx, ly = _world_to_bev_px(lp[0], lp[1])
        dr.ellipse([lx - 6, ly - 6, lx + 6, ly + 6], fill=(0, 255, 0))
    if rp is not None:
        rx, ry = _world_to_bev_px(rp[0], rp[1])
        dr.ellipse([rx - 6, ry - 6, rx + 6, ry + 6], fill=(255, 0, 255))
    dr.rectangle([0, 0, BEV_W, 20], fill=(0, 0, 0))
    dr.text((4, 3), f"{title} yaw={math.degrees(pose[2]):+.1f}d", fill=(255, 255, 255))
    return im


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--recordings", type=Path, default=Path.home() / "gm461_recordings")
    parser.add_argument("--out", type=Path, default=REPO / "assets/reference_motions/human_demos.jsonl")
    parser.add_argument("--failures-out", type=Path, default=REPO / "assets/reference_motions/human_failures.jsonl")
    parser.add_argument("--verify-img", type=Path, default=None)
    parser.add_argument("--segments", type=int, default=5)
    args = parser.parse_args()

    u_stand, v_stand = _build_bev_sampler(TRAY_IMG_CORNERS_STANDING)
    u_kneel, v_kneel = _build_bev_sampler(TRAY_IMG_CORNERS_KNEELING)
    take_dirs = sorted(Path(p) for p in glob.glob(str(args.recordings / "*")) if Path(p).is_dir())

    successes, failures, skipped = [], [], []
    verify_imgs = []
    prim_counts: Counter[str] = Counter()

    for idx, tdir in enumerate(take_dirs):
        if tdir.name in SKIP_TAKES:
            skipped.append((tdir.name, SKIP_TAKES[tdir.name]))
            continue
        short_id = tdir.name.split("_")[-2] + "_" + tdir.name.split("_")[-1] if "booth_" in tdir.name else tdir.name
        u_map, v_map = (u_kneel, v_kneel) if short_id in KNEELING_CAMERA_TAKES else (u_stand, v_stand)
        rec, vim = process_take(
            tdir, u_map, v_map, n_segments=args.segments,
            save_verify_frame=(args.verify_img is not None and len(verify_imgs) < 8 and tdir.name.endswith(("04", "10", "21", "22", "24", "28", "29", "30"))),
        )
        if vim is not None:
            verify_imgs.append(vim)
        if rec["outcome"] == "failure":
            failures.append(rec)
        else:
            successes.append(rec)
            prim_counts.update(rec["primitive_sequence"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in successes) + "\n")
    args.failures_out.parent.mkdir(parents=True, exist_ok=True)
    args.failures_out.write_text("\n".join(json.dumps(r) for r in failures) + "\n")

    if args.verify_img is not None and verify_imgs:
        args.verify_img.parent.mkdir(parents=True, exist_ok=True)
        sheet = Image.new("RGB", (BEV_W * len(verify_imgs), BEV_H))
        for i, im in enumerate(verify_imgs):
            sheet.paste(im, (i * BEV_W, 0))
        sheet.save(args.verify_img, quality=85)
        print(f"Saved BEV verification strip -> {args.verify_img}")

    total_steps = sum(len(r["steps"]) for r in successes)
    kneeling_ok = sum(1 for r in successes if r["posture"] == "kneeling_g1_height")
    print(f"Extracted {len(successes)} success episodes ({kneeling_ok} kneeling G1-height, {len(successes) - kneeling_ok} standing; {total_steps} steps) -> {args.out}")
    print(f"Extracted {len(failures)} failure episodes -> {args.failures_out}")
    print(f"Skipped {len(skipped)} non-demo takes: {skipped}")
    print(f"Primitive breakdown (successes): {dict(prim_counts.most_common())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

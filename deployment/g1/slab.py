"""Slab (insulation batt) and fill measurement from the depth camera, in the box frame.

Box frame (config/tags_box.json): origin at the near-left outer TOP corner, x along the near long
side (0..1.31), y across the box (0..0.6175), z = 0 at the rim top, cavity base at z = -0.116,
rim 5 cm wide on all four sides.

Pipeline per depth frame:
  depth (mm) -> points in the optical frame -> torso frame (URDF mount) -> box frame (robot pose from
  the localizer + IMU roll/pitch) -> z offset from the rim points (the torso height above the rim is
  not known well enough) -> 1 cm height map over the cavity -> slab mask and fill numbers.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .boxfit import BOX_L, BOX_W, min_area_rect
from .geometry import T, T_2d, T_TORSO_OPT, inv, rpy_to_R

RIM = 0.05
RIM_TOL = 0.06      # lateral slack when looking for rim points (box pose error)
CAV_L, CAV_W, CAV_D = BOX_L - 2 * RIM, BOX_W - 2 * RIM, 0.116
CELL = 0.01


@dataclass
class SlabEstimate:
    z_off: float                    # metres subtracted so the rim top sits at z = 0
    n_rim: int                      # depth points used for that
    hmap: np.ndarray                # (ny, nx) height above rim top over the cavity, nan where unseen
    seen_frac: float                # cavity cells with any depth
    slab_mask: np.ndarray           # cells with something above the cavity base
    fill_frac: float                # slab cells / seen cells
    proud_frac: float               # slab cells above the rim / slab cells
    z_mean: float                   # mean slab height above rim (negative = below rim)
    z_max: float
    rect: tuple | None = None       # slab min-area rectangle in box frame: (cx, cy, yaw, L, W)
    points: np.ndarray | None = None  # (N,3) cavity points in box frame, for the 3D view
    stats: dict = field(default_factory=dict)


def backproject(depth_mm: np.ndarray, intr, step: int = 3, z_min: float = 0.2, z_max: float = 3.0):
    """Depth image -> (N,3) points in the optical frame (x right, y down, z forward), metres."""
    fx, fy, cx, cy = intr
    d = depth_mm[::step, ::step].astype(np.float32) / 1000.0
    v, u = np.mgrid[0:depth_mm.shape[0]:step, 0:depth_mm.shape[1]:step]
    m = (d > z_min) & (d < z_max)
    z = d[m]
    x = (u[m] - cx) / fx * z
    y = (v[m] - cy) / fy * z
    return np.stack([x, y, z], 1)


def to_box_frame(pts_opt: np.ndarray, robot_xyyaw, box_world_xyyaw, rpy=(0.0, 0.0, 0.0)):
    """Optical-frame points -> box frame, z offset still unknown (torso assumed at box z=0)."""
    r, p, _ = rpy
    T_torso_up = T(rpy_to_R(r, p, 0.0))             # IMU roll/pitch: level the torso
    T_world_torso = T_2d(*robot_xyyaw) @ T_torso_up
    T_box_world = inv(T_2d(*box_world_xyyaw))
    M = T_box_world @ T_world_torso @ T_TORSO_OPT
    return (M[:3, :3] @ pts_opt.T).T + M[:3, 3]


def estimate(depth_mm, intr, robot_xyyaw=None, box_world_xyyaw=None, rpy=(0.0, 0.0, 0.0), step: int = 3,
             slab_above_base: float = 0.02, z_off_prior: float | None = None, T_box_opt=None) -> SlabEstimate | None:
    """Either (robot pose, box pose in the world, IMU rpy) or a direct 4x4 `T_box_opt` (optical frame -> box
    frame, e.g. from boxdepth.fit_box_depth, which also carries the measured plane tilt)."""
    if T_box_opt is not None:
        po = backproject(depth_mm, intr, step)
        pts = (T_box_opt[:3, :3] @ po.T).T + T_box_opt[:3, 3]
    else:
        pts = to_box_frame(backproject(depth_mm, intr, step), robot_xyyaw, box_world_xyyaw, rpy)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    inside = (x > -0.05) & (x < BOX_L + 0.05) & (y > -0.05) & (y < BOX_W + 0.05)
    if inside.sum() < 100:
        return None
    px, py, pz = x[inside], y[inside], z[inside]
    # Rim top: the box pose can be 5-10 cm off (lidar fit, tag noise), so a thin ring footprint is not
    # reliable. Use the geometry instead: rim top and cavity base are two horizontal plateaus exactly
    # CAV_D apart; the upper of the best-matching pair is the rim. Fallbacks: previous frame's offset,
    # then the highest plateau with points mostly on the (widened) ring.
    interior = (px > RIM) & (px < BOX_L - RIM) & (py > RIM) & (py < BOX_W - RIM)
    ring = ~((px > RIM + RIM_TOL) & (px < BOX_L - RIM - RIM_TOL) & (py > RIM + RIM_TOL) & (py < BOX_W - RIM - RIM_TOL))
    z_off, n_rim = None, 0
    if len(pz) >= 100:
        edges = np.arange(pz.min(), pz.max() + 0.01, 0.01)
        hist, _ = np.histogram(pz, bins=edges)
        centres = edges[:-1] + 0.005
        peaks = [k for k in range(len(hist)) if hist[k] >= max(15, 0.03 * hist.max())
                 and (k == 0 or hist[k] >= hist[k - 1]) and (k == len(hist) - 1 or hist[k] >= hist[k + 1])]
        best = None
        for i in peaks:                       # lower (base)
            for j in peaks:                   # upper (rim)
                dz = centres[j] - centres[i]
                if abs(dz - CAV_D) > 0.02:
                    continue
                sel_j = (pz >= edges[j] - 0.01) & (pz < edges[j + 1] + 0.01)
                frac = float(ring[sel_j].mean()) if sel_j.any() else 0.0
                score = math.sqrt(hist[i] * hist[j]) * (0.5 + frac)
                if best is None or score > best[0]:
                    best = (score, j, sel_j)
        if best is not None:
            _, j, sel_j = best
            z_off, n_rim = float(np.median(pz[sel_j & ring])) if (sel_j & ring).sum() >= 20 else float(np.median(pz[sel_j])), int(sel_j.sum())
        elif z_off_prior is None and peaks:
            cand = [(float(ring[(pz >= edges[k]) & (pz < edges[k + 1])].mean()), k) for k in peaks]
            cand = [c for c in cand if c[0] > 0.6]
            if cand:
                k = max(cand, key=lambda c: centres[c[1]])[1]
                sel = (pz >= edges[k] - 0.01) & (pz < edges[k + 1] + 0.01) & ring
                z_off, n_rim = float(np.median(pz[sel])), int(sel.sum())
    if z_off is None:
        if z_off_prior is not None:
            z_off = z_off_prior
        else:
            if interior.sum() < 50:
                return None
            z_off = float(np.percentile(pz[interior], 20)) + CAV_D     # cavity base fallback
    pz = pz - z_off
    # 1 cm height map over the cavity: median per cell
    cx_ = px[interior] - RIM
    cy_ = py[interior] - RIM
    cz_ = pz[interior]
    nx, ny = int(round(CAV_L / CELL)), int(round(CAV_W / CELL))
    ix = np.clip((cx_ / CELL).astype(int), 0, nx - 1)
    iy = np.clip((cy_ / CELL).astype(int), 0, ny - 1)
    flat = iy * nx + ix
    order = np.argsort(flat)
    flat_s, z_s = flat[order], cz_[order]
    hmap = np.full(nx * ny, np.nan, np.float32)
    if len(flat_s):
        bounds = np.flatnonzero(np.diff(flat_s)) + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(flat_s)]])
        for s_, e_ in zip(starts, ends):
            hmap[flat_s[s_]] = np.median(z_s[s_:e_])
    hmap = hmap.reshape(ny, nx)
    seen = ~np.isnan(hmap)
    seen_frac = float(seen.mean())
    slab = seen & (hmap > -CAV_D + slab_above_base)
    n_seen, n_slab = int(seen.sum()), int(slab.sum())
    fill = n_slab / max(n_seen, 1)
    proud = float((hmap[slab] > 0.01).mean()) if n_slab else 0.0
    zm = float(hmap[slab].mean()) if n_slab else float("nan")
    zx = float(hmap[slab].max()) if n_slab else float("nan")
    rect = None
    if n_slab > 50:
        yy, xx = np.nonzero(slab)
        xy = np.stack([xx * CELL + CELL / 2 + RIM, yy * CELL + CELL / 2 + RIM], 1)
        yaw, (rcx, rcy), (L, W) = min_area_rect(xy)
        rect = (float(rcx), float(rcy), float(yaw), float(L), float(W))
    pts_box = np.stack([px[interior], py[interior], cz_], 1)
    if len(pts_box) > 20000:
        pts_box = pts_box[:: len(pts_box) // 20000 + 1]
    return SlabEstimate(z_off, n_rim, hmap, seen_frac, slab, fill, proud, zm, zx, rect, pts_box,
                        {"n_inside": int(inside.sum()), "n_interior": int(interior.sum()),
                         "n_slab_cells": n_slab, "n_seen_cells": n_seen})


def to_policy_3d(est: SlabEstimate | None) -> dict | None:
    """Convert a live `SlabEstimate` (box frame: origin near-left outer top corner, z=0 at rim)
    into the tray-centered 3D policy input dict:
      - `along_m`, `across_m`, `yaw_rad` (+along=robot's left, +across=away, +yaw=CCW from above)
      - `corner_heights_m`: `(z_near_L, z_near_R, z_far_L, z_far_R)` (95th-percentile height above
        rim in each quadrant of `est.hmap`; `0.0` = flush seated, `+0.116` = perched on rails).
    """
    if est is None or est.rect is None:
        return None
    rcx, rcy, yaw, L, W = est.rect
    along_m = (BOX_L / 2.0) - float(rcx)
    across_m = float(rcy) - (BOX_W / 2.0)
    yaw_rad = float(yaw)

    hmap = est.hmap
    ny, nx = hmap.shape
    my, mx = max(ny // 2, 1), max(nx // 2, 1)

    def _q95(patch: np.ndarray) -> float:
        valid = patch[np.isfinite(patch)]
        return float(np.percentile(valid, 95)) if valid.size >= 5 else 0.0

    corners_m = (
        _q95(hmap[:my, :mx]),   # near_L
        _q95(hmap[:my, mx:]),   # near_R
        _q95(hmap[my:, :mx]),   # far_L
        _q95(hmap[my:, mx:]),   # far_R
    )
    return {
        "along_m": along_m,
        "across_m": across_m,
        "yaw_rad": yaw_rad,
        "along_cm": round(along_m * 100.0, 2),
        "across_cm": round(across_m * 100.0, 2),
        "yaw_deg": round(math.degrees(yaw_rad), 2),
        "corner_heights_m": corners_m,
        "corner_heights_cm": {
            "near_L": round(corners_m[0] * 100.0, 2),
            "near_R": round(corners_m[1] * 100.0, 2),
            "far_L": round(corners_m[2] * 100.0, 2),
            "far_R": round(corners_m[3] * 100.0, 2),
        },
        "rect_size_m": (float(L), float(W)),
        "fill_frac": float(est.fill_frac),
        "proud_frac": float(est.proud_frac),
    }

"""Find the wall mock-up (a 1.31 x 0.6175 m timber box, 12.8 cm high, lying on a table) in a lidar scan.

Input points are in the torso frame (x fwd, y left, z up, origin ~0.75 m above the floor when
standing). The rim top is the highest horizontal surface of the mock-up: a 5 cm wide rectangular ring.
We pick the points in a thin z band at that height and fit an axis-aligned-after-rotation rectangle.
Output: box centre (x, y) and the yaw of its long axis in the torso frame, how well the found size
matches, and the rim height. Yaw is only defined mod 180 deg for a rectangle; pass `prior_yaw` to pick
the branch closest to a known heading.
"""
import math
from dataclasses import dataclass

import numpy as np

BOX_L, BOX_W, BOX_H = 1.31, 0.6175, 0.128     # outer, metres (measured 27 Nov)


@dataclass
class BoxFit:
    x: float              # box CENTRE in the torso frame
    y: float
    yaw: float            # long axis direction, torso frame, (-pi/2, pi/2] or near prior_yaw
    z_rim: float          # rim top height in torso frame
    size: tuple           # (length, width) found
    n: int                # points used
    quality: float        # 0..1, 1 = size matches, dense

    @property
    def origin(self):
        """(x, y, yaw) of the box frame origin = near-left outer corner (config/tags_box.json convention):
        centre minus (L/2, W/2) along the box axes. Only right if yaw is on the correct 180 deg branch."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (self.x - c * BOX_L / 2 + s * BOX_W / 2, self.y - s * BOX_L / 2 - c * BOX_W / 2, self.yaw)


def surface_candidates(pts: np.ndarray, z_min: float = -0.7, z_max: float = 0.35, bin_m: float = 0.02, max_r: float = 4.0):
    """Every dense horizontal surface between z_min and z_max: list of (z_centre, points within +-1.5 bins)."""
    z = pts[:, 2]
    m = (z > z_min) & (z < z_max) & (np.hypot(pts[:, 0], pts[:, 1]) < max_r)
    if m.sum() < 50:
        return []
    sub = pts[m]
    edges = np.arange(z_min, z_max + bin_m, bin_m)
    hist, _ = np.histogram(sub[:, 2], bins=edges)
    thresh = max(40, 0.15 * hist.max())
    out = []
    for k in range(len(hist)):
        if hist[k] >= thresh and (k == 0 or hist[k] >= hist[k - 1]) and (k == len(hist) - 1 or hist[k] > hist[k + 1]):
            zc = edges[k] + bin_m / 2
            out.append((float(zc), sub[np.abs(sub[:, 2] - zc) < 1.5 * bin_m]))
    return out


def clusters_2d(xy: np.ndarray, cell: float = 0.08, min_pts: int = 40):
    """Connected components of occupied grid cells (8-neighbourhood). Returns list of point arrays."""
    g = np.floor(xy / cell).astype(int)
    cells, inv_idx = np.unique(g, axis=0, return_inverse=True)
    index = {tuple(c): i for i, c in enumerate(cells)}
    label = -np.ones(len(cells), int)
    comp = 0
    for i, c in enumerate(cells):
        if label[i] >= 0:
            continue
        stack = [i]; label[i] = comp
        while stack:
            j = stack.pop()
            cj = cells[j]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = index.get((cj[0] + dx, cj[1] + dy))
                    if n is not None and label[n] < 0:
                        label[n] = comp; stack.append(n)
        comp += 1
    out = []
    pt_label = label[inv_idx]
    for c in range(comp):
        sel = xy[pt_label == c]
        if len(sel) >= min_pts:
            out.append(sel)
    return out


def rim_band(pts, **kw):
    """Compat: highest candidate surface."""
    c = surface_candidates(pts)
    return (c[-1][0], c[-1][1]) if c else (None, None)


def min_area_rect(xy: np.ndarray, coarse_deg: float = 3.0):
    """Orientation (rad), centre, (length, width) of the min-area bounding rectangle, long axis first.
    Vectorised over angles; extents are 1-99 percentiles so a few stray points do not inflate the box."""
    def sweep(angles_deg):
        r = np.radians(angles_deg)
        c, s = np.cos(r), np.sin(r)
        u = xy[:, 0:1] * c + xy[:, 1:2] * s            # (N, A)
        v = -xy[:, 0:1] * s + xy[:, 1:2] * c
        lo_u, hi_u = np.percentile(u, [1, 99], axis=0); lo_v, hi_v = np.percentile(v, [1, 99], axis=0)
        area = (hi_u - lo_u) * (hi_v - lo_v)
        i = int(np.argmin(area))
        return angles_deg[i], (lo_u[i], hi_u[i], lo_v[i], hi_v[i])
    a0, _ = sweep(np.arange(0.0, 90.0, coarse_deg))
    a, (lo_u, hi_u, lo_v, hi_v) = sweep(np.arange(a0 - coarse_deg, a0 + coarse_deg, 0.25))
    r = math.radians(a)
    c, s = math.cos(r), math.sin(r)
    cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
    cx, cy = cu * c - cv * s, cu * s + cv * c
    lu, lv = hi_u - lo_u, hi_v - lo_v
    if lu >= lv:
        return r, (cx, cy), (lu, lv)
    return r + math.pi / 2, (cx, cy), (lv, lu)


def fit_box(pts: np.ndarray, prior_yaw: float | None = None, size_tol: float = 0.15) -> BoxFit | None:
    """Best (z surface, 2D cluster) whose min-area rectangle matches the box outer size."""
    best = None
    for zc, band in surface_candidates(pts):
        for cl in clusters_2d(band[:, :2]):
            yaw, (cx, cy), (L, W) = min_area_rect(cl)
            dL, dW = L - BOX_L, W - BOX_W
            if abs(dL) > size_tol or abs(dW) > size_tol:
                continue
            fill = len(cl) / max(L * W / (0.06 * 0.06), 1)          # points per 6 cm cell of the footprint
            quality = max(0.0, 1.0 - math.hypot(dL, dW) / size_tol) * min(1.0, fill)
            if best is None or quality > best.quality:
                yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
                best = BoxFit(float(cx), float(cy), float(yaw), zc, (float(L), float(W)), int(len(cl)), float(quality))
    if best is not None and prior_yaw is not None:
        cand = [best.yaw, best.yaw + math.pi, best.yaw - math.pi]
        best.yaw = min(cand, key=lambda a: abs((a - prior_yaw + math.pi) % (2 * math.pi) - math.pi))
    return best

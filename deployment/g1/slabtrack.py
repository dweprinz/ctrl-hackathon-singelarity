"""Slab (insulation batt) tracking in the box frame: shared by the live world model and the offline scripts.

Box frame (config/tags_box.json): origin near-left outer TOP corner, x along the near long side, y away from
the robot, z = 0 at the rim top. The batt is cut to the cavity: 1.21 x 0.5175 x 0.116 m.

  HeightMap   1 cm grid over the tray and its surroundings; per cell the top height (EMA) + last-seen time.
              add(points_box, t) from any depth source; merge(z, t) from another map (e.g. the external camera).
  rim_level   per-frame correction so the visible rim top lies at z = 0 (removes height / tilt error of a
              depth frame placed with an imperfect pose).
  fit_slab    known-size block in the live map: position, yaw, top height, tilt; once a corner is below the
              rim, the tray walls force the footprint into the cavity.
"""
import math

import cv2
import numpy as np

from . import slab as slabmod
from .boxfit import BOX_H, BOX_L, BOX_W

SLAB_L, SLAB_W, SLAB_T = slabmod.CAV_L, slabmod.CAV_W, slabmod.CAV_D     # the batt is cut to the cavity: 1.21 x 0.5175 x 0.116
RIM = slabmod.RIM
GX0, GX1, GY0, GY1, CELL = -0.35, BOX_L + 0.35, -0.35, BOX_W + 0.35, 0.01
TABLE_Z = -BOX_H                                                         # tray lies on a table top
WALL_TOL = 0.02       # a corner more than this below the rim top counts as inside the cavity
WALL_CLEAR = 0.015    # batt vs cavity play when inside (compressible, cut ~to size), per side


class HeightMap:
    """Box-frame 1 cm grid over the tray and its surroundings.

    Two update modes:
      * no variances given (offline scripts): per cell an EMA of the top height (alpha) + last-seen time.
      * variances given (live world model): per cell a 1-D Kalman filter. The prior variance grows with time
        (q_per_s, so pushes are tracked), each measurement carries its own variance (depth noise of its source,
        e.g. ~5 mm at 1 m for the head D435, ~1.5 cm at 1.5 m for the GM461), so close / precise sources win.
    """

    def __init__(self, keep_s=20.0, alpha=0.3, q_per_s=0.02 ** 2, var0=0.05 ** 2):
        self.nx, self.ny = int(round((GX1 - GX0) / CELL)), int(round((GY1 - GY0) / CELL))
        self.z = np.full((self.ny, self.nx), np.nan, np.float32)
        self.var = np.full((self.ny, self.nx), np.nan, np.float32)
        self.t = np.full((self.ny, self.nx), -1e9)
        self.src = np.full((self.ny, self.nx), -1, np.int8)          # which source last updated the cell (caller's id)
        self.t_src = {}                                               # source id -> per-cell time of its last update
        self.keep_s, self.alpha, self.q_per_s, self.var0 = keep_s, alpha, q_per_s, var0
        xs = GX0 + (np.arange(self.nx) + 0.5) * CELL; ys = GY0 + (np.arange(self.ny) + 0.5) * CELL
        self.X, self.Y = np.meshgrid(xs, ys)
        inside_outer = (self.X > 0) & (self.X < BOX_L) & (self.Y > 0) & (self.Y < BOX_W)
        self.cavity = (self.X > RIM) & (self.X < BOX_L - RIM) & (self.Y > RIM) & (self.Y < BOX_W - RIM)
        self.rim = inside_outer & ~self.cavity
        self.outside = ~inside_outer

    def _update(self, flat_ok, zm, t, rm=None, src=None):
        """Fold measurements zm (variance rm, or EMA if None) into cells flat_ok at time t."""
        if src is not None:
            self.src.reshape(-1)[flat_ok] = src
            ts = self.t_src.setdefault(src, np.full(self.z.shape, -1e9))
            ts.reshape(-1)[flat_ok] = t
        Z = self.z.reshape(-1); V = self.var.reshape(-1); Tt = self.t.reshape(-1)
        old = Z[flat_ok]
        stale = np.isnan(old) | (t - Tt[flat_ok] > self.keep_s)
        if rm is None:
            Z[flat_ok] = np.where(stale, zm, old + self.alpha * (zm - old))
        else:
            vp = np.nan_to_num(V[flat_ok], nan=self.var0) + self.q_per_s * np.maximum(t - Tt[flat_ok], 0.0)
            k = np.where(stale, 1.0, vp / (vp + rm))
            Z[flat_ok] = np.where(stale, zm, old + k * (zm - old))
            V[flat_ok] = np.where(stale, rm, (1.0 - k) * vp)
        Tt[flat_ok] = t

    def add(self, pts, t, var=None, n_cap=8, src=None):
        """Points (N,3) in the box frame; var = per-point height variance (N,) to use the Kalman mode."""
        m = (pts[:, 0] > GX0) & (pts[:, 0] < GX1) & (pts[:, 1] > GY0) & (pts[:, 1] < GY1) & (pts[:, 2] > -0.4) & (pts[:, 2] < 0.4)
        p = pts[m]
        if len(p) < 50:
            return
        ix = ((p[:, 0] - GX0) / CELL).astype(int); iy = ((p[:, 1] - GY0) / CELL).astype(int)
        flat = iy * self.nx + ix
        cnt = np.bincount(flat, minlength=self.nx * self.ny)
        s = np.bincount(flat, weights=p[:, 2], minlength=self.nx * self.ny)
        ok = np.flatnonzero(cnt >= 2)
        zf = (s[ok] / cnt[ok]).astype(np.float32)
        rm = None
        if var is not None:
            sv = np.bincount(flat, weights=np.asarray(var)[m], minlength=self.nx * self.ny)
            rm = (sv[ok] / cnt[ok]) / np.minimum(cnt[ok], n_cap)   # averaging helps, but errors are correlated: cap
        self._update(ok, zf, t, rm, src)

    def merge(self, z, t, alpha=None, var=None, src=None):
        """Fold another source's grid (same shape, NaN = unseen) taken at time t into this map; var = its variance grid."""
        okm = ~np.isnan(z)
        if not okm.any():
            return
        ok = np.flatnonzero(okm.reshape(-1))
        if var is None:
            a0 = self.alpha
            if alpha is not None:
                self.alpha = alpha
            self._update(ok, z.reshape(-1)[ok], t, None)
            self.alpha = a0
        else:
            v = var.reshape(-1)[ok]
            self._update(ok, z.reshape(-1)[ok], t, np.where(np.isnan(v), self.var0, v), src)

    def snapshot(self, t):
        """Live cells as a float32 grid (NaN elsewhere), e.g. to send to another process."""
        return np.where(self.live(t), self.z, np.nan).astype(np.float32)

    def seen_by(self, src, t, max_age):
        """Cells this source updated within max_age seconds of t."""
        ts = self.t_src.get(src)
        return np.zeros(self.z.shape, bool) if ts is None else (t - ts < max_age) & ~np.isnan(self.z)

    def snapshot_var(self, t):
        return np.where(self.live(t), self.var, np.nan).astype(np.float32)

    def live(self, t):
        return (t - self.t < self.keep_s) & ~np.isnan(self.z)


def rim_level(pts, tol_xy=0.015, tol_z=0.05):
    """Depth points (box frame, from the fused pose) -> correction z(x, y) that puts the visible rim top at
    z = 0, or None. Rim = the 5 cm ring (shrunk by tol_xy for pose error), points within tol_z of 0.
    Full plane if the rim points span both directions, else offset + slope along the visible strip."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    outer = (x > tol_xy) & (x < BOX_L - tol_xy) & (y > tol_xy) & (y < BOX_W - tol_xy)
    inner = (x > RIM - tol_xy) & (x < BOX_L - RIM + tol_xy) & (y > RIM - tol_xy) & (y < BOX_W - RIM + tol_xy)
    m = outer & ~inner & (np.abs(z) < tol_z)
    if m.sum() < 150:
        return None
    X, Y, Z = x[m], y[m], z[m]
    for _ in range(2):                                   # fit, drop outliers (batt fibres over the rim, edges), refit
        sx, sy = np.ptp(X), np.ptp(Y)
        if sx > 0.3 and sy > 0.3:
            A = np.stack([np.ones_like(X), X, Y], 1)
        elif sx > 0.3:
            A = np.stack([np.ones_like(X), X, np.zeros_like(X)], 1)
        elif sy > 0.3:
            A = np.stack([np.ones_like(X), np.zeros_like(X), Y], 1)
        else:
            A = np.stack([np.ones_like(X), np.zeros_like(X), np.zeros_like(X)], 1)
        c, *_ = np.linalg.lstsq(A, Z, rcond=None)
        keep = np.abs(Z - A @ c) < 0.012
        if keep.sum() < 100:
            return None
        X, Y, Z = X[keep], Y[keep], Z[keep]
    c0, cx, cy = (float(v) for v in c)
    if abs(cx) > 0.1 or abs(cy) > 0.1:                   # > ~6 deg: not the rim
        return None
    return lambda xx, yy: c0 + cx * xx + cy * yy


def fit_slab(hm, t, prior=None):
    """Known-size block (SLAB_L x SLAB_W) in the live height map. Cells are 'slab' (above the cavity base,
    or above the rim top) or 'not slab' (visible rim top, visible cavity base, table). Correlate a rotated
    rectangle with (slab - not slab) over yaw; then a plane through the slab cells inside -> top height + tilt."""
    live = hm.live(t)
    if live.sum() < 400:
        return None
    z = np.where(live, hm.z, np.nan)
    with np.errstate(invalid="ignore"):
        above_rim = z > 0.025
        in_cav_up = hm.cavity & (z > -SLAB_T + 0.03)
        slab = live & (above_rim | in_cav_up)
        rim_vis = live & hm.rim & (np.abs(z) < 0.015)
        base_vis = live & hm.cavity & (z < -SLAB_T + 0.02)
        table = live & hm.outside & (z < -0.06)
    S = slab.astype(np.float32) - 1.5 * (rim_vis | base_vis | table).astype(np.float32)
    if slab.sum() < 200:
        return {"seen": float(live[hm.cavity].mean()), "slab_cells": int(slab.sum())}
    yaw0 = prior["yaw"] if prior and "yaw" in prior else 0.0
    # search window for the centre: around the last fit (the batt does not jump), else around the cavity
    # centre (it is placed on the tray). Partial views otherwise let the block slide along the long side.
    win = (np.abs(hm.X - BOX_L / 2) < 0.25) & (np.abs(hm.Y - BOX_W / 2) < 0.15)
    pull = 0.0
    if prior and "cx" in prior:          # soft pull to the last fit: breaks the tie when only part of it is seen
        pull = 15.0 * ((hm.X - prior["cx"]) ** 2 + (hm.Y - prior["cy"]) ** 2) / 0.10 ** 2
    L, W = SLAB_L / CELL, SLAB_W / CELL

    def search(win_, yaws, pull_):
        best = None
        for y_ in yaws:
            n = int(math.ceil(math.hypot(L, W))) | 1
            g = np.arange(n) - n // 2
            KX, KY = np.meshgrid(g, g)                     # kernel col = +x, row = +y (same as the grid)
            ku = KX * math.cos(y_) + KY * math.sin(y_); kv = -KX * math.sin(y_) + KY * math.cos(y_)
            k = ((np.abs(ku) < L / 2) & (np.abs(kv) < W / 2)).astype(np.float32)
            R = cv2.filter2D(S, -1, k, borderType=cv2.BORDER_CONSTANT)
            R = np.where(win_, R - pull_, -1e9)
            iy, ix = np.unravel_index(int(np.argmax(R)), R.shape)
            if best is None or R[iy, ix] > best[0]:
                best = (float(R[iy, ix]), GX0 + (ix + 0.5) * CELL, GY0 + (iy + 0.5) * CELL, y_)
        return best

    def plane(cx, cy, yaw):
        c, s_ = math.cos(yaw), math.sin(yaw)
        u = (hm.X - cx) * c + (hm.Y - cy) * s_; v = -(hm.X - cx) * s_ + (hm.Y - cy) * c
        inside = (np.abs(u) < SLAB_L / 2) & (np.abs(v) < SLAB_W / 2)
        sel = slab & inside
        if sel.sum() < 100:
            return None
        A = np.stack([np.ones(sel.sum()), u[sel], v[sel]], 1)
        coef, *_ = np.linalg.lstsq(A, z[sel], rcond=None)
        keep = np.abs(z[sel] - A @ coef) < 0.03
        coef, *_ = np.linalg.lstsq(A[keep], z[sel][keep], rcond=None)
        top, gu, gv = (float(x) for x in coef)
        corners_bottom = [top + gu * su * SLAB_L / 2 + gv * sv * SLAB_W / 2 - SLAB_T for su in (-1, 1) for sv in (-1, 1)]
        return top, gu, gv, float(sel.sum() / inside.sum()), min(corners_bottom)

    score, cx, cy, yaw = search(win, yaw0 + np.radians(np.arange(-12, 12.1, 1.0)), pull)
    pl = plane(cx, cy, yaw)
    if pl is None:
        return None
    # Tray walls: a batt corner below the rim top can only be inside the cavity. The batt is cut to the
    # cavity size, so then its footprint IS the cavity up to compression: re-search within that clearance.
    constrained = False
    if pl[4] < -WALL_TOL:
        win_c = (np.abs(hm.X - BOX_L / 2) <= WALL_CLEAR + 1e-6) & (np.abs(hm.Y - BOX_W / 2) <= WALL_CLEAR + 1e-6)
        ymax = math.degrees(math.atan2(2 * WALL_CLEAR, SLAB_L))
        r_ = search(win_c, np.radians(np.arange(-ymax, ymax + 1e-6, max(ymax / 3, 0.25))), 0.0)
        pl_c = plane(r_[1], r_[2], r_[3])
        if pl_c is not None:
            score, cx, cy, yaw = r_; pl = pl_c; constrained = True
    top, gu, gv, covered, bottom_min = pl
    return {"cx": cx, "cy": cy, "yaw": yaw, "top": top, "tilt_u": math.degrees(math.atan(gu)), "tilt_v": math.degrees(math.atan(gv)),
            "dx": cx - BOX_L / 2, "dy": cy - BOX_W / 2, "covered": covered, "seen": float(live[hm.cavity].mean()),
            "slab_cells": int(slab.sum()), "score": score, "in_tray": constrained, "bottom_min": bottom_min}




def slab_to_dict(fit):
    """JSON-safe copy of a fit_slab result (floats / bools only)."""
    return None if fit is None else {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in fit.items()}


def frame_map(pts_box, keep_level=True, z_cut=0.25):
    """One depth frame (points already in the box frame) -> (HeightMap holding just this frame, levelled?).
    Rim levelling when the rim is in view; points more than z_cut above the rim (arms, torso) dropped."""
    lev = rim_level(pts_box) if keep_level else None
    if lev is not None:
        pts_box = pts_box.copy(); pts_box[:, 2] -= lev(pts_box[:, 0], pts_box[:, 1])
    hm = HeightMap(keep_s=1e9, alpha=1.0)
    hm.add(pts_box[pts_box[:, 2] < z_cut], 0.0)
    return hm, lev is not None


class SlabFilter:
    """Kalman filter on the slab state x = [cx, cy, yaw, top, tilt_u, tilt_v] (box frame, m / rad).

    predict  random walk; the batt only moves when pushed, but then fast (top drops ~10 cm in a few s), so the
             process noise is sized for that and the uncertainty grows while nothing sees the slab.
    update   one fit_slab result; its noise grows with how little of the slab was seen (1 - covered) and is
             smaller once the tray walls pin the footprint (in_tray). Chi-square gate (6 dof, 99.9 %); a run of
             rejections means the slab really moved -> re-initialise from the fit.
    """
    Q = np.array([0.02, 0.02, math.radians(2.0), 0.03, math.radians(2.0), math.radians(2.0)]) ** 2   # per s
    GATE = 22.46
    MAX_REJECT = 3

    def __init__(self):
        self.x = None
        self.P = None
        self.t = None
        self.n_upd = self.n_rej = self._rej_row = 0
        self.last_m2 = 0.0

    @staticmethod
    def meas(fit):
        z = np.array([fit["cx"], fit["cy"], fit["yaw"], fit["top"], math.radians(fit["tilt_u"]), math.radians(fit["tilt_v"])])
        miss = 1.0 - float(np.clip(fit.get("covered", 0.5), 0.0, 1.0))
        sx = 0.01 if fit.get("in_tray") else 0.015 + 0.15 * miss            # along the box: weakly seen unless walled in
        sy = 0.01 if fit.get("in_tray") else 0.01 + 0.05 * miss
        R = np.diag([sx, sy, math.radians(1.0 + 4.0 * miss), 0.006 + 0.03 * miss, math.radians(1.5 + 3 * miss), math.radians(1.5 + 3 * miss)]) ** 2
        return z, R

    def predict(self, t):
        if self.x is None:
            return
        dt = max(0.0, t - self.t)
        self.P = self.P + np.diag(self.Q * dt)
        self.t = t

    def update(self, fit, t):
        """-> True if accepted (or (re)initialised), False if gated out."""
        z, R = self.meas(fit)
        if self.x is None:
            self.x, self.P, self.t = z, R.copy(), t
            return True
        self.predict(t)
        nu = z - self.x
        nu[2] = (nu[2] + math.pi) % (2 * math.pi) - math.pi
        S = self.P + R
        m2 = float(nu @ np.linalg.solve(S, nu)); self.last_m2 = m2
        if m2 > self.GATE:
            self.n_rej += 1; self._rej_row += 1
            if self._rej_row >= self.MAX_REJECT:
                self.x, self.P, self._rej_row = z, R.copy(), 0
                return True
            return False
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ nu
        self.P = (np.eye(6) - K) @ self.P
        self.n_upd += 1; self._rej_row = 0
        return True

    def state(self):
        """Dict in the fit_slab format (+ sigma) for obs.slab, or None."""
        if self.x is None:
            return None
        cx, cy, yaw, top, tu, tv = (float(v) for v in self.x)
        sd = np.sqrt(np.diag(self.P))
        return {"cx": cx, "cy": cy, "yaw": yaw, "top": top, "tilt_u": math.degrees(tu), "tilt_v": math.degrees(tv),
                "dx": cx - BOX_L / 2, "dy": cy - BOX_W / 2,
                "sigma": {"xy": float(max(sd[0], sd[1])), "yaw_deg": float(math.degrees(sd[2])), "top": float(sd[3])}}

"""Depth and slab height maps from the GM461 human recordings, in the tray's frame, to compare with the sim.

The GM461 recorded no depth stream (frames.csv: depth_ok 0), but every frame has the left/right IR pair
under an active dot projector, plus the stereo calibration. Semi-global matching on the rectified pair
gives depth to about 1 cm at 1.5 m. Everything stays local: recordings and outputs live under
~/gm461_recordings (confidential partner data; never commit or upload).

    python tools/rec_depth.py depth TAKE                 IR pairs -> per-frame point clouds (rectified left camera)
    python tools/rec_depth.py tray TAKE --corners ...    fit the tray frame from 4 outer top-rim corners (rectified px)
    python tools/rec_depth.py slab TAKE                  per-frame height map of the slab top, in tray coordinates

TAKE is a folder under ~/gm461_recordings (or its booth_NN suffix). Outputs go to ~/gm461_recordings/_depth/<take>/.
Tray coordinates are the sim's (slab_policy): x along the tray (robot's right +), y across (away from the
robot +), z up from the rim top; origin at the target cavity's centre.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.home() / "gm461_recordings"
OUT = ROOT / "_depth"
STEP = 2                                   # keep every 2nd pixel of the point clouds (640x400)


def take_dir(name):
    path = Path(name)
    if path.is_dir():
        return path
    hits = [p for p in ROOT.iterdir() if p.is_dir() and p.name.endswith(name)]
    if len(hits) != 1:
        sys.exit(f"no single take matches {name!r}: {[p.name for p in hits]}")
    return hits[0]


def calibration(take):
    c = json.loads((take / "calib.json").read_text())
    src, der = c["sources"], c["derived"]
    arr = lambda x: np.array(x["values"] if isinstance(x, dict) else x, dtype=np.float64)
    fit = lambda d: max(n for n in (4, 5, 8, 12, 14) if n <= len(d))
    KL, KR = arr(der["K_left"]).reshape(3, 3), arr(der["K_right"]).reshape(3, 3)
    DL, DR = arr(src["Left"]["Distortion"]).ravel(), arr(src["Right"]["Distortion"]).ravel()
    T = arr(der["T_left_to_right"]).reshape(4, 4)
    return KL, DL[:fit(DL)], KR, DR[:fit(DR)], T[:3, :3], T[:3, 3].reshape(3, 1) / 1000.0     # mm -> m


def ir_pairs(take):
    """All IR frames of a take: {frame: {"/left": uint16 HxW, "/right": ...}}."""
    from rerun.chunk import RrdReader
    frames = {}
    for chunk in RrdReader(take / "recording.rrd").stream().collect().stream():
        if chunk.entity_path not in ("/left", "/right"):
            continue
        batch = chunk.to_record_batch()
        for frame, buf, fmt in zip(batch.column("frame").to_pylist(), batch.column("Image:buffer").to_pylist(),
                                   batch.column("Image:format").to_pylist()):
            frame = frame[0] if isinstance(frame, list) else frame
            fmt = fmt[0] if isinstance(fmt, list) else fmt
            data = buf[0] if isinstance(buf, list) and buf and isinstance(buf[0], (bytes, list)) else buf
            raw = np.frombuffer(bytes(data), np.uint8)
            w, h = fmt["width"], fmt["height"]
            image = raw.view(np.uint16).reshape(h, w) if raw.size == 2 * w * h else raw.reshape(h, w)
            frames.setdefault(frame, {})[chunk.entity_path] = image
    return {f: v for f, v in sorted(frames.items()) if len(v) == 2}


def depth(args):
    import cv2
    take = take_dir(args.take)
    out = OUT / take.name
    out.mkdir(parents=True, exist_ok=True)
    KL, DL, KR, DR, R, t = calibration(take)
    pairs = ir_pairs(take)
    h, w = next(iter(pairs.values()))["/left"].shape
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, DL, KR, DR, (w, h), R, t, alpha=0)
    maps = [cv2.initUndistortRectifyMap(K, D, Rr, P, (w, h), cv2.CV_32FC1) for K, D, Rr, P in ((KL, DL, R1, P1), (KR, DR, R2, P2))]
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=7, P1=8 * 49, P2=32 * 49,
                                 uniquenessRatio=8, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_HH)

    def eight(image):
        v = image.astype(np.float32)
        lo, hi = np.percentile(v, 1), np.percentile(v, 99.5)
        return ((v - lo) / max(hi - lo, 1) * 255).clip(0, 255).astype(np.uint8)

    clouds, irs, numbers = [], [], []
    for frame, pair in pairs.items():
        left = cv2.remap(eight(pair["/left"]), *maps[0], cv2.INTER_LINEAR)
        right = cv2.remap(eight(pair["/right"]), *maps[1], cv2.INTER_LINEAR)
        disparity = sgbm.compute(left, right).astype(np.float32) / 16
        xyz = cv2.reprojectImageTo3D(disparity, Q)
        valid = (disparity > 1) & np.isfinite(xyz[..., 2]) & (xyz[..., 2] > 0.3) & (xyz[..., 2] < 4.0)
        xyz[~valid] = np.nan
        clouds.append(xyz[::STEP, ::STEP].astype(np.float16))
        irs.append(left[::STEP, ::STEP])
        numbers.append(frame)
        print(f"\r{take.name}: frame {frame} ({valid.mean():.0%} valid)", end="", flush=True)
    np.savez_compressed(out / "clouds.npz", xyz=np.stack(clouds), ir=np.stack(irs), frames=np.array(numbers),
                        P1=P1, R1=R1, step=STEP)
    print(f"\n-> {out / 'clouds.npz'} ({len(numbers)} frames)")


# Tray model, tray-local (origin at the cavity centre, z = 0 at the rim top). From dimensions.json.
INNER = np.array([1.21, 0.5175]) / 2          # half cavity length, width
RIM = 0.05                                    # rim width
DEPTH_CAVITY = 0.116


def load(take):
    data = np.load(OUT / take.name / "clouds.npz")
    return {k: data[k] for k in data.files}


def median_view(clouds):
    """Per-pixel median over the take: the person moves, the tray does not."""
    return np.nanmedian(clouds["xyz"].astype(np.float32), axis=0), np.median(clouds["ir"], axis=0).astype(np.uint8)


def corners_image(args):
    """The median IR image with a pixel grid, to read the rim corners from (full-resolution rectified px)."""
    from PIL import Image, ImageDraw
    take = take_dir(args.take)
    _, ir = median_view(load(take))
    step = int(load(take)["step"])
    im = Image.fromarray(ir).convert("RGB").resize((ir.shape[1] * step, ir.shape[0] * step))
    draw = ImageDraw.Draw(im)
    for u in range(0, im.width, 50):
        draw.line([(u, 0), (u, im.height)], fill=(0, 90, 160) if u % 100 else (0, 160, 255))
        if u % 100 == 0: draw.text((u + 2, 2), str(u), fill=(255, 255, 0))
    for v in range(0, im.height, 50):
        draw.line([(0, v), (im.width, v)], fill=(0, 90, 160) if v % 100 else (0, 160, 255))
        if v % 100 == 0: draw.text((2, v + 2), str(v), fill=(255, 255, 0))
    path = OUT / take.name / "median_ir_grid.png"
    im.save(path)
    print(path)


def kabsch(model, seen):
    """Rotation R and translation t with seen ~ R @ model + t."""
    mc, sc = model.mean(0), seen.mean(0)
    U, _, Vt = np.linalg.svd((model - mc).T @ (seen - sc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, sc - R @ mc


def tray(args):
    """Fit camera -> tray from the rim's centre line at the 4 corners (picked in the median IR image),
    then refine height and tilt with a plane through all rim points."""
    from PIL import Image, ImageDraw
    take = take_dir(args.take)
    clouds = load(take)
    xyz, ir = median_view(clouds)
    step = int(clouds["step"])
    picked = np.array([[float(v) for v in c.split(",")] for c in args.corners])     # (u, v) full-res px
    seen = []
    for u, v in picked:
        r, c = int(round(v / step)), int(round(u / step))
        window = xyz[max(r - 3, 0):r + 4, max(c - 3, 0):c + 4].reshape(-1, 3)
        seen.append(np.nanmedian(window, axis=0))
    seen = np.array(seen)
    if np.isnan(seen).any():
        sys.exit(f"no depth at a picked corner: {seen}")
    half = INNER + RIM / 2                     # rim centre line
    model = np.array([[-half[0], -half[1], 0], [half[0], -half[1], 0], [half[0], half[1], 0], [-half[0], half[1], 0]])
    R, t = kabsch(model, seen)                 # camera point = R @ tray point + t
    residual = np.linalg.norm(seen - (model @ R.T + t), axis=1)
    # refine: rim points in tray coordinates, plane z = a x + b y + c, then fold the plane into the transform
    pts = xyz.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    local = (pts - t) @ R
    outer, inner = INNER + RIM, INNER
    on_rim = ((np.abs(local[:, 0]) < outer[0]) & (np.abs(local[:, 1]) < outer[1]) &
              ((np.abs(local[:, 0]) > inner[0] + 0.01) | (np.abs(local[:, 1]) > inner[1] + 0.01)) & (np.abs(local[:, 2]) < 0.03))
    rim = local[on_rim]
    A = np.c_[rim[:, 0], rim[:, 1], np.ones(len(rim))]
    (a, b, c), *_ = np.linalg.lstsq(A, rim[:, 2], rcond=None)
    normal = np.array([-a, -b, 1.0]); normal /= np.linalg.norm(normal)
    axis = np.cross([0, 0, 1.0], normal); angle = np.arcsin(np.linalg.norm(axis))
    if np.linalg.norm(axis) > 1e-9:
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        tilt = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K   # rotates z onto the rim normal
    else:
        tilt = np.eye(3)
    R2, t2 = R @ tilt, t + R @ np.array([0, 0, c])
    local2 = (rim @ R.T + t - t2) @ R2
    print(f"corner residuals {np.round(100 * residual, 1)} cm; rim points {len(rim)}; plane tilt {np.degrees(angle):.2f} deg, "
          f"offset {100 * c:+.1f} cm; rim height spread after refit {100 * np.std(local2[:, 2]):.1f} cm")
    out = OUT / take.name
    (out / "tray.json").write_text(json.dumps({"R": R2.tolist(), "t": t2.tolist(), "corners_px": picked.tolist(),
                                               "residual_cm": (100 * residual).round(2).tolist()}, indent=1))
    # check image: the tray model projected over the median IR image
    P1 = clouds["P1"]
    im = Image.fromarray(ir).convert("RGB").resize((ir.shape[1] * step, ir.shape[0] * step))
    draw = ImageDraw.Draw(im)
    def project(p):
        q = P1 @ np.r_[p @ R2.T + t2, 1.0]
        return q[0] / q[2], q[1] / q[2]
    for (hx, hy), z, colour in (((outer[0], outer[1]), 0, (0, 255, 0)), ((inner[0], inner[1]), 0, (255, 200, 0)),
                                ((inner[0], inner[1]), -DEPTH_CAVITY, (255, 80, 80))):
        box = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy), (-hx, -hy)]
        draw.line([project(np.array([x, y, z])) for x, y in box], fill=colour, width=2)
    for u, v in picked:
        draw.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(255, 0, 255), width=2)
    im.save(out / "tray_check.png")
    print(out / "tray_check.png")


def tray_auto(args):
    """Fit the tray without corner picking. (1) Rim plane: RANSAC over the take's median cloud for the plane
    through a seed patch on a rail (--seed u,v,u,v in full-res px) with the most points within 1 cm.
    (2) In that plane, a 2D search for the outer rectangle (1.31 x 0.618 m) that holds the most of those
    points, penalising plane points just outside it. Writes tray.json and tray_check.png like `tray`."""
    from PIL import Image, ImageDraw
    take = take_dir(args.take)
    clouds = load(take)
    xyz, ir = median_view(clouds)
    step = int(clouds["step"])
    u0, v0, u1, v1 = [int(x) // step for x in args.seed.split(",")]
    seed = xyz[v0:v1, u0:u1].reshape(-1, 3); seed = seed[np.isfinite(seed).all(1)]
    pts = xyz.reshape(-1, 3); pts = pts[np.isfinite(pts).all(1)]
    rng = np.random.default_rng(0)
    best = (0, None)
    sub = pts[rng.choice(len(pts), min(40000, len(pts)), replace=False)]
    for _ in range(1500):
        a, b = seed[rng.integers(len(seed))], pts[rng.integers(len(pts))]
        c = pts[rng.integers(len(pts))]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        if np.median(np.abs((seed - a) @ n)) > 0.01:
            continue
        count = np.count_nonzero(np.abs((sub - a) @ n) < 0.01)
        if count > best[0]:
            best = (count, (n, a))
    n, a = best[1]
    inl = pts[np.abs((pts - a) @ n) < 0.01]
    centre = inl.mean(0)                                   # least-squares refit
    n = np.linalg.svd(inl - centre)[2][2]
    if n @ (np.zeros(3) - centre) < 0:                     # normal points towards the camera side (up)
        n = -n
    inl = pts[np.abs((pts - centre) @ n) < 0.012]
    e1 = np.cross(n, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    flat = np.c_[(inl - centre) @ e1, (inl - centre) @ e2]
    outer = INNER + RIM
    c0 = flat.mean(0)
    sample = flat[np.random.default_rng(1).choice(len(flat), min(3000, len(flat)), replace=False)]

    def score(yaw, dx, dy):
        rot = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        q = (sample - c0 - (dx, dy)) @ rot.T
        inside = (np.abs(q[:, 0]) < outer[0]) & (np.abs(q[:, 1]) < outer[1])
        near = (np.abs(q[:, 0]) < outer[0] + 0.15) & (np.abs(q[:, 1]) < outer[1] + 0.15)
        ring = inside & ((np.abs(q[:, 0]) > INNER[0]) | (np.abs(q[:, 1]) > INNER[1]))
        return ring.sum() + 0.3 * inside.sum() - 3 * (near & ~inside).sum()

    best = max(((score(y, x, z), (y, x, z)) for y in np.radians(np.arange(0, 180, 3.0))
                for x in np.arange(-0.4, 0.41, 0.04) for z in np.arange(-0.4, 0.41, 0.04)), key=lambda r: r[0])
    for span, stepsize in ((np.radians(3), 0.04), (np.radians(1), 0.01), (np.radians(0.3), 0.004)):   # refine
        y0, x0, z0 = best[1]
        best = max(((score(y, x, z), (y, x, z)) for y in np.linspace(y0 - span, y0 + span, 7)
                    for x in np.linspace(x0 - stepsize, x0 + stepsize, 7) for z in np.linspace(z0 - stepsize, z0 + stepsize, 7)), key=lambda r: r[0])
    yaw, dx, dy = best[1]
    # tray axes in camera coordinates
    ex = np.cos(yaw) * e1 + np.sin(yaw) * e2
    ey = -np.sin(yaw) * e1 + np.cos(yaw) * e2
    origin = centre + (c0[0] + dx) * e1 + (c0[1] + dy) * e2
    if np.cross(ex, ey) @ n < 0:
        ey = -ey
    # orientation: +y across, away from the person (args.person = which tray-local side they stand on)
    R = np.c_[ex, ey, n]
    if args.flip_x:
        R = R @ np.diag([-1, -1, 1])
    print(f"rim plane {best[0]:.0f} score; {len(inl)} plane points; yaw {np.degrees(yaw):.0f} deg")
    out = OUT / take.name
    (out / "tray.json").write_text(json.dumps({"R": R.tolist(), "t": origin.tolist(), "method": "auto", "seed": args.seed}, indent=1))
    P1 = clouds["P1"]
    im = Image.fromarray(ir).convert("RGB").resize((ir.shape[1] * step, ir.shape[0] * step))
    draw = ImageDraw.Draw(im)
    def project(p):
        q = P1 @ np.r_[R @ p + origin, 1.0]
        return q[0] / q[2], q[1] / q[2]
    for (hx, hy), z, colour in (((outer[0], outer[1]), 0, (0, 255, 0)), ((INNER[0], INNER[1]), 0, (255, 200, 0)),
                                ((INNER[0], INNER[1]), -DEPTH_CAVITY, (255, 80, 80))):
        box = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy), (-hx, -hy)]
        draw.line([project(np.array([x, y, z])) for x, y in box], fill=colour, width=2)
    for label, p in (("+x", (0.5, 0, 0)), ("+y", (0, 0.25, 0))):
        draw.line([project(np.zeros(3)), project(np.array(p))], fill=(255, 0, 255), width=3)
        draw.text(project(np.array(p)), label, fill=(255, 0, 255))
    im.save(out / "tray_check.png")
    print(out / "tray_check.png")


def slab(args):
    """Per frame: points in tray coordinates, binned on a 2 cm grid over the cavity and rails; each cell's
    median height. Cells whose points reach more than 25 cm above the rim (arms, a body) are left empty."""
    take = take_dir(args.take)
    clouds = load(take)
    frame_info = json.loads((OUT / take.name / "tray.json").read_text())
    R, t = np.array(frame_info["R"]), np.array(frame_info["t"])
    cell = 0.02
    xs = np.arange(-INNER[0] - 0.08, INNER[0] + 0.08 + 1e-9, cell)
    ys = np.arange(-INNER[1] - 0.10, INNER[1] + 0.10 + 1e-9, cell)
    maps = np.full((len(clouds["frames"]), len(xs), len(ys)), np.nan, np.float32)
    for f, xyz in enumerate(clouds["xyz"]):
        pts = xyz.reshape(-1, 3).astype(np.float32)
        pts = pts[np.isfinite(pts).all(1)]
        local = (pts - t) @ R
        ix = np.floor((local[:, 0] - xs[0] + cell / 2) / cell).astype(int)
        iy = np.floor((local[:, 1] - ys[0] + cell / 2) / cell).astype(int)
        keep = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys)) & (local[:, 2] > -0.2) & (local[:, 2] < 0.6)
        ix, iy, z = ix[keep], iy[keep], local[keep, 2]
        flat = ix * len(ys) + iy
        order = np.argsort(flat)
        flat, z = flat[order], z[order]
        bounds = np.flatnonzero(np.diff(flat)) + 1
        for chunk_cells, chunk_z in zip(np.split(flat, bounds), np.split(z, bounds)):
            if len(chunk_z) < 3 or chunk_z.max() > 0.25:
                continue
            maps[f, chunk_cells[0] // len(ys), chunk_cells[0] % len(ys)] = np.median(chunk_z)
    np.savez_compressed(OUT / take.name / "heights.npz", z=maps, x=xs, y=ys, frames=clouds["frames"])
    # summary per frame: mean height of bands over the cavity
    inside_x = np.abs(xs) < INNER[0] - 0.04
    def band(lo, hi, axis="y"):
        sel = (ys >= lo) & (ys < hi)
        return np.nanmean(maps[:, inside_x][:, :, sel].reshape(len(maps), -1), axis=1)
    near, mid, far = band(-INNER[1], -INNER[1] + 0.08), band(-0.06, 0.06), band(INNER[1] - 0.08, INNER[1])
    ends = [np.nanmean(maps[:, (xs > s * INNER[0] - 0.10) & (xs < s * INNER[0]) if s > 0 else (xs < s * INNER[0] + 0.10) & (xs > s * INNER[0])][:, :, np.abs(ys) < INNER[1]].reshape(len(maps), -1), axis=1) for s in (-1, 1)]
    seen = np.isfinite(maps[:, inside_x][:, :, np.abs(ys) < INNER[1]]).mean(axis=(1, 2))
    print("frame  near   mid   far   -end  +end  (cm above rim; seen)")
    for f, frame in enumerate(clouds["frames"]):
        print(f"{frame:5d} {100*near[f]:5.1f} {100*mid[f]:5.1f} {100*far[f]:5.1f} {100*ends[0][f]:5.1f} {100*ends[1][f]:5.1f}  {seen[f]:.0%}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("depth"); p.add_argument("take"); p.set_defaults(run=depth)
    p = sub.add_parser("grid", help="median IR image with a pixel grid, for picking the tray corners"); p.add_argument("take"); p.set_defaults(run=corners_image)
    p = sub.add_parser("tray"); p.add_argument("take")
    p.add_argument("--corners", nargs=4, required=True, help="u,v of the rim centre line at the corners, in order (-x,-y) (+x,-y) (+x,+y) (-x,+y)")
    p.set_defaults(run=tray)
    p = sub.add_parser("tray-auto"); p.add_argument("take"); p.add_argument("--seed", required=True, help="u0,v0,u1,v1 patch on a rail top")
    p.add_argument("--flip-x", action="store_true", help="turn the fitted frame by 180 deg about z"); p.set_defaults(run=tray_auto)
    p = sub.add_parser("slab"); p.add_argument("take"); p.set_defaults(run=slab)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()

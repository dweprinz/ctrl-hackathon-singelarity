#!/usr/bin/env python3
"""Mounted tags vs the layout file: which tags are turned (90/180/270 deg in their own plane) and which
are in the wrong spot. Needs photos that show 2+ tags at once (any camera; the tags' relative poses are
compared, so the camera pose does not matter).

    uv run scripts/tag_survey.py --tags config/tags_box.json --image a.jpg b.jpg c.jpg     # phone photos
    uv run scripts/tag_survey.py --tags config/tags_box.json --camera remote --frames 30   # G1 head camera
    ... --write                                                                            # patch the json

Take photos from ~0.5-1.5 m so every tag is seen together with neighbours: the right end with a
corner of the rim, the near side with a corner, the rim from above. Phone intrinsics are guessed from
--fov-deg (fine for telling 90 deg turns apart; the distance check is then only approximate).

A turn is solved per tag so all photos agree best, assuming most tags are mounted right (ties keep 0).
--write stores it in the layout as yaw (flat tags) or as a 7th entry spin_deg (upright tags).
"""
import argparse
import itertools
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1.aruco import ArucoLocalizer  # noqa: E402
from g1.geometry import T, inv  # noqa: E402


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def ang(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def tag_poses(loc, gray, K):
    """{id: [T_cam_tag, ...]} for one image: both IPPE solutions (small or far tags often flip, so the
    pair check below takes whichever combination agrees best)."""
    corners, ids, _ = loc.det.detectMarkers(gray)
    out = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.flatten()):
        i = int(i)
        if i not in loc.tags:
            continue
        n, rv, tv, err = cv2.solvePnPGeneric(loc.obj(i), c.reshape(4, 2).astype(np.float32), K, None,
                                             flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if n:
            out[i] = [T(cv2.Rodrigues(r)[0], t.flatten()) for r, t in zip(rv, tv)]
    return out


def solve(loc, views):
    """views: list of {id: [T_cam_tag candidates]}. Returns ({id: k quarter turns}, pair stats, ids seen)."""
    pairs = []  # (a, b, [measured R_ab candidates], measured distance)
    for v in views:
        for a, b in itertools.combinations(sorted(v), 2):
            Rs = [(inv(Ta) @ Tb)[:3, :3] for Ta in v[a] for Tb in v[b]]
            pairs.append((a, b, Rs, float(np.linalg.norm(v[b][0][:3, 3] - v[a][0][:3, 3]))))

    def err(a, b, ka, kb, Rs):
        Ra = loc.tags[a][:3, :3] @ Rz(ka * math.pi / 2)
        Rb = loc.tags[b][:3, :3] @ Rz(kb * math.pi / 2)
        return min(ang((Ra.T @ Rb).T @ Rm) for Rm in Rs)
    seen = sorted({i for v in views for i in v})
    k = {i: 0 for i in seen}

    def cost(i, ki):
        c = 0.0
        for a, b, Rm, _ in pairs:
            if i not in (a, b):
                continue
            ka, kb = (ki, k[b]) if a == i else (k[a], ki)
            c += min(err(a, b, ka, kb, Rm), 60.0)
        return c

    for _ in range(10):  # coordinate descent; ties keep the current turn (start: all 0)
        changed = False
        for i in seen:
            costs = [cost(i, q) for q in range(4)]
            best = min(range(4), key=lambda q: (round(costs[q], 1), q != k[i]))
            if best != k[i] and costs[best] < costs[k[i]] - 1.0:
                k[i], changed = best, True
        if not changed:
            break

    stats = {}
    for a, b, Rs, dm in pairs:
        dl = float(np.linalg.norm(loc.tags[b][:3, 3] - loc.tags[a][:3, 3]))
        stats.setdefault((a, b), []).append((err(a, b, k[a], k[b], Rs), dm, dl))
    return k, stats, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    ap.add_argument("--image", nargs="+")
    ap.add_argument("--camera", choices=["remote", "webcam", "realsense"])
    ap.add_argument("--frames", type=int, default=30, help="live camera: frames to collect")
    ap.add_argument("--fov-deg", type=float, default=68, help="photos: horizontal field of view (phone main camera ~65-75)")
    ap.add_argument("--intr", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"), help="photos: known intrinsics")
    ap.add_argument("--write", action="store_true", help="store the solved turns in the layout json")
    a = ap.parse_args()
    loc = ArucoLocalizer(a.tags)

    views = []
    if a.image:
        for p in a.image:
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise SystemExit(f"cannot read {p}")
            h, w = img.shape
            if a.intr:
                fx, fy, cx, cy = a.intr
            else:
                fx = fy = (w / 2) / math.tan(math.radians(a.fov_deg) / 2)
                cx, cy = w / 2, h / 2
            v = tag_poses(loc, img, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
            print(f"{p}: tags {sorted(v)}")
            if len(v) >= 2:
                views.append(v)
    else:
        from g1.camera import make_camera
        cam = make_camera(a.camera)
        try:
            while len(views) < a.frames:
                rgb, _, intr = cam.read()
                if rgb is None:
                    time.sleep(0.05)
                    continue
                fx, fy, cx, cy = intr
                v = tag_poses(loc, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
                print(f"frame {len(views)}: tags {sorted(v)}")
                if len(v) >= 2:
                    views.append(v)
                time.sleep(0.2)
        finally:
            cam.close()
    if not views:
        raise SystemExit("no image showed 2+ known tags together")

    k, stats, seen = solve(loc, views)
    print("\npair checks (after turns): angle error, measured vs layout distance")
    for (a_, b_), rows in sorted(stats.items()):
        e = np.median([r[0] for r in rows]); dm = np.median([r[1] for r in rows]); dl = rows[0][2]
        flag = "  <-- check" if e > 15 or abs(dm - dl) > max(0.08, 0.12 * dl) else ""
        print(f"  {a_:2d}-{b_:<2d}  {e:5.1f} deg   {dm:5.3f} vs {dl:5.3f} m  (n={len(rows)}){flag}")
    unseen = sorted(set(loc.tags) - set(seen))
    print("\nturns (in the tag's own plane, counter-clockwise looking at the tag):")
    for i in seen:
        print(f"  tag {i}: {k[i] * 90:3d} deg" + ("" if k[i] == 0 else "   <-- mounted turned"))
    if unseen:
        print(f"  not seen with a neighbour: {unseen}")

    if a.write and any(k.values()):
        cfg = json.loads(Path(a.tags).read_text())
        for i, q in k.items():
            if not q:
                continue
            v = cfg["tags"][str(i)]
            if len(v) > 5 and v[5]:  # upright: spin about its own normal
                v += [None] * (7 - len(v))
                v[6] = ((v[6] or 0) + q * 90) % 360
            else:
                v[3] = (v[3] + q * 90 + 180) % 360 - 180
            cfg["tags"][str(i)] = v
        text = json.dumps(cfg, indent=2)
        text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", text)
        Path(a.tags).write_text(text + "\n")
        print(f"\nwrote {a.tags}")


if __name__ == "__main__":
    main()

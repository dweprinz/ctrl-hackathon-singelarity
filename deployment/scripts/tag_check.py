#!/usr/bin/env python3
"""Which ArUco tags are these? Tries every common dictionary on a photo or a live camera.

    uv run scripts/tag_check.py --image photo.jpg                    # phone photo of the mounted tags
    uv run scripts/tag_check.py --camera remote --size-mm 80         # live, G1 head camera via pc2_cam_server
    uv run scripts/tag_check.py --camera webcam

Prints dictionary, ids, pixel size per tag, and (with --size-mm and a calibrated camera) distance.
Use it to fill config/*.json: "dictionary", "size_m", ids.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DICTS = [f"DICT_{b}X{b}_{n}" for b in (4, 5, 6, 7) for n in (50, 100, 250, 1000)] + \
        ["DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_16h5", "DICT_APRILTAG_25h9", "DICT_APRILTAG_36h11"]


def scan(gray, dicts):
    hits = {}
    for name in dicts:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)), p)
        corners, ids, _ = det.detectMarkers(gray)
        if ids is not None and len(ids):
            hits[name] = (corners, ids.flatten())
    # A 4x4_50 tag is also a valid 4x4_100/250/1000 tag: report the smallest dict of each family.
    seen, out = set(), {}
    for name, (c, ids) in hits.items():
        key = (name.split("_")[1], tuple(sorted(ids)))
        if key in seen:
            continue
        seen.add(key)
        out[name] = (c, ids)
    return out


def report(hits, intr=None, size_m=None):
    if not hits:
        print("no tags found")
        return
    for name, (corners, ids) in hits.items():
        print(f"{name}: ids {sorted(int(i) for i in ids)}")
        for c, i in sorted(zip(corners, ids), key=lambda t: t[1]):
            pts = c.reshape(4, 2)
            side = float(np.mean(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)))
            line = f"   id {int(i):3d}  side {side:5.0f} px  centre ({pts[:, 0].mean():.0f}, {pts[:, 1].mean():.0f})"
            if intr is not None and size_m:
                fx, fy, cx, cy = intr
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
                s = size_m / 2
                obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
                ok, rv, tv = cv2.solvePnP(obj, pts.astype(np.float32), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    line += f"  dist {np.linalg.norm(tv):.2f} m"
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--camera", choices=["remote", "webcam", "realsense"])
    ap.add_argument("--size-mm", type=float, help="black-square side, for distance readout")
    ap.add_argument("--dict", help="only this dictionary (faster live)")
    ap.add_argument("--save", help="save the annotated frame here")
    a = ap.parse_args()
    dicts = [a.dict] if a.dict else DICTS
    size_m = a.size_mm / 1000 if a.size_mm else None

    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f"cannot read {a.image}")
        hits = scan(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), dicts)
        report(hits)
        if a.save:
            for c, ids in hits.values():
                cv2.aruco.drawDetectedMarkers(img, c, ids.reshape(-1, 1))
            cv2.imwrite(a.save, img)
        return

    from g1.camera import make_camera
    cam = make_camera(a.camera)
    try:
        while True:
            rgb, _, intr = cam.read()
            if rgb is None:
                time.sleep(0.05)
                continue
            print(f"\n--- {time.strftime('%H:%M:%S')}  {rgb.shape[1]}x{rgb.shape[0]}")
            hits = scan(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dicts)
            report(hits, intr, size_m)
            if a.save:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                for c, ids in hits.values():
                    cv2.aruco.drawDetectedMarkers(bgr, c, ids.reshape(-1, 1))
                cv2.imwrite(a.save, bgr)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()


if __name__ == "__main__":
    main()

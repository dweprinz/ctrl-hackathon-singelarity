#!/usr/bin/env python3
"""Runs ON PC2. Grabs the head RealSense (aligned rgb + depth), serves frames over plain TCP.

    ~/miniconda3/envs/teleimager/bin/python pc2_cam_server.py [--port 5600] [--fps 15] [--jpeg 80]

Wire format per frame (little endian):
    magic b"RSF1" | u32 header_len | header json | u32 jpeg_len | jpeg bytes | u32 depth_len | depth png bytes
header: {"t": wall_time, "w":.., "h":.., "fx","fy","cx","cy", "depth_scale_mm": ..}
Depth is uint16 millimetres, PNG-compressed (lossless, ~3x). One client at a time, latest frame only.
No deps beyond pyrealsense2 + opencv + numpy (all present in the teleimager env).
"""
import argparse
import json
import socket
import struct
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5600)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=848)   # 848x480 = full 87x58 deg depth FOV, 69 deg rgb
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--jpeg", type=int, default=80)
    a = ap.parse_args()

    pipe = rs.pipeline()
    cfg = rs.config()
    sfps = a.fps if a.fps in (6, 15, 30, 60) else 30     # 848x480 depth only exists at 15/30
    cfg.enable_stream(rs.stream.color, a.width, a.height, rs.format.rgb8, sfps)
    cfg.enable_stream(rs.stream.depth, a.width, a.height, rs.format.z16, sfps)
    prof = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    depth_scale_mm = prof.get_device().first_depth_sensor().get_depth_scale() * 1000.0
    base = {"w": a.width, "h": a.height, "fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy,
            "depth_scale_mm": depth_scale_mm}
    print("realsense up", base, flush=True)

    latest = {"buf": None, "seq": 0}
    lock = threading.Lock()

    def grab():
        period = 1.0 / a.fps
        t_last = 0.0
        while True:
            frames = align.process(pipe.wait_for_frames())
            now = time.time()
            if now - t_last < period:
                continue
            t_last = now
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            if not c or not d:
                continue
            rgb = np.asanyarray(c.get_data())
            depth = (np.asanyarray(d.get_data()).astype(np.float32) * depth_scale_mm).astype(np.uint16)
            ok1, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, a.jpeg])
            ok2, dpng = cv2.imencode(".png", depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not (ok1 and ok2):
                continue
            hdr = json.dumps(dict(base, t=now)).encode()
            buf = b"".join([b"RSF1", struct.pack("<I", len(hdr)), hdr,
                            struct.pack("<I", len(jpg)), jpg.tobytes(),
                            struct.pack("<I", len(dpng)), dpng.tobytes()])
            with lock:
                latest["buf"] = buf
                latest["seq"] += 1

    threading.Thread(target=grab, daemon=True).start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", a.port))
    srv.listen(1)
    print(f"serving on :{a.port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("client", addr, flush=True)
        sent_seq = 0
        try:
            while True:
                with lock:
                    buf, seq = latest["buf"], latest["seq"]
                if buf is None or seq == sent_seq:
                    time.sleep(0.005)
                    continue
                conn.sendall(buf)
                sent_seq = seq
        except (BrokenPipeError, ConnectionResetError):
            print("client gone", flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    main()

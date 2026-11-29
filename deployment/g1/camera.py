"""Camera grabbers. read() -> (rgb HxWx3 uint8, depth HxW uint16 mm or None, (fx, fy, cx, cy) or None).

Raw grabbers block on the next frame (~33 ms at 30 fps). ThreadedCamera wraps one so the
control loop never waits: it returns the latest frame, or (None, None, None) if nothing new.
"""
import threading

import numpy as np


class ThreadedCamera:
    def __init__(self, cam):
        self.cam = cam
        self.lock = threading.Lock()
        self.latest = (None, None, None)
        self.seq = 0
        self._taken = 0
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        import time
        fails = 0
        while self.running:
            try:
                rgb, depth, intr = self.cam.read()
            except Exception as e:                      # a single bad read must not kill the stream for the rest of the run
                fails += 1
                if fails in (1, 10, 100) or fails % 1000 == 0:
                    print(f"[camera] read failed ({fails}): {e}")
                time.sleep(min(2.0, 0.1 * fails))
                if hasattr(self.cam, "reconnect"):
                    try:
                        self.cam.reconnect()
                        print("[camera] reconnected")
                    except Exception as e2:
                        if fails in (1, 10, 100):
                            print(f"[camera] reconnect failed: {e2}")
                continue
            fails = 0
            if rgb is None:
                continue
            with self.lock:
                self.latest = (rgb, depth, intr)
                self.seq += 1

    def read(self):
        """Latest frame if newer than the last one handed out, else (None, None, None)."""
        with self.lock:
            if self.seq == self._taken:
                return None, None, None
            self._taken = self.seq
            return self.latest

    def close(self):
        self.running = False
        self.th.join(timeout=2.0)
        self.cam.close()


class WebcamCamera:
    """Laptop webcam, for testing the pipeline. No depth."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"webcam {index} failed to open")

    def read(self):
        ok, bgr = self.cap.read()
        if not ok:
            return None, None, None
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB), None, None

    def close(self):
        self.cap.release()


class RealSenseCamera:
    """G1 head RealSense (D435i). Aligned colour + depth. Needs `pip install pyrealsense2` on the machine with the USB."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        prof = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intr = (i.fx, i.fy, i.ppx, i.ppy)
        self.depth_scale_mm = prof.get_device().first_depth_sensor().get_depth_scale() * 1000.0

    def read(self):
        frames = self.align.process(self.pipe.wait_for_frames(timeout_ms=1000))
        c, d = frames.get_color_frame(), frames.get_depth_frame()
        if not c:
            return None, None, None
        rgb = np.asanyarray(c.get_data())
        depth = (np.asanyarray(d.get_data()) * self.depth_scale_mm).astype(np.uint16) if d else None
        return rgb, depth, self.intr

    def close(self):
        self.pipe.stop()


class RemoteCamera:
    """Client for scripts/pc2_cam_server.py running on PC2. Blocks per frame, so wrap in ThreadedCamera."""

    def __init__(self, host: str = "192.168.123.164", port: int = 5600):
        import json
        import socket
        import struct

        import cv2
        self.cv2, self.json, self.struct, self.socket = cv2, json, struct, socket
        self.host, self.port = host, port
        self.intr = None
        self.sock = None
        self.reconnect()

    def reconnect(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = self.socket.create_connection((self.host, self.port), timeout=5.0)
        self.sock.setsockopt(self.socket.IPPROTO_TCP, self.socket.TCP_NODELAY, 1)

    def _recv(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("camera server closed")
            buf += chunk
        return bytes(buf)

    def read(self):
        magic = self._recv(4)
        if magic != b"RSF1":
            raise ConnectionError(f"bad frame magic {magic!r}")
        (hl,) = self.struct.unpack("<I", self._recv(4))
        hdr = self.json.loads(self._recv(hl))
        (jl,) = self.struct.unpack("<I", self._recv(4))
        jpg = self._recv(jl)
        (dl,) = self.struct.unpack("<I", self._recv(4))
        dpng = self._recv(dl)
        bgr = self.cv2.imdecode(np.frombuffer(jpg, np.uint8), self.cv2.IMREAD_COLOR)
        depth = self.cv2.imdecode(np.frombuffer(dpng, np.uint8), self.cv2.IMREAD_UNCHANGED)
        self.intr = (hdr["fx"], hdr["fy"], hdr["cx"], hdr["cy"])
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB), depth, self.intr

    def close(self):
        self.sock.close()


def make_camera(kind: str):
    if kind in (None, "none"):
        return None
    if kind == "webcam":
        return ThreadedCamera(WebcamCamera())
    if kind == "realsense":
        return ThreadedCamera(RealSenseCamera())
    if kind == "remote":
        return ThreadedCamera(RemoteCamera())
    raise ValueError(kind)

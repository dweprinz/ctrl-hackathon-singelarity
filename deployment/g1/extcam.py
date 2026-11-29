"""Client for scripts/extcam_server.py (external GM461 camera): background thread, keeps only the newest message.

    ext = ExtCamClient("127.0.0.1:5700"); ext.start()
    m = ext.latest()          # ExtCamMsg or None; m.t is the observation time (host clock, latency removed)
"""
import json
import socket
import struct
import threading
import time
import zlib
from dataclasses import dataclass

import numpy as np

MAGIC = b"EXT1"


@dataclass
class ExtCamMsg:
    t: float                        # observation time (host clock)
    seq: int
    T_box_cam: np.ndarray | None    # RGB camera pose in the box frame (4x4); None until tags were seen
    K_rgb: np.ndarray
    rgb_wh: tuple
    slab: dict | None               # the server's own slab fit (fit_slab dict) or None
    grid: np.ndarray | None         # (ny, nx) float32 box-frame height map, NaN = unseen (g1/slabtrack grid)
    cloud: np.ndarray | None        # (N, 3) float32 box-frame points (downsampled)
    jpeg: bytes | None              # RGB frame, only every few messages
    depth_png: bytes | None         # 16-bit PNG depth preview (mm, half res), sent with the RGB frame
    levelled: bool
    proc_ms: float
    pose_info: str
    t_rx: float                     # host time received


def _recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("extcam server closed the connection")
        buf += chunk
    return bytes(buf)


def _recv_block(s):
    (n,) = struct.unpack("<I", _recv_exact(s, 4))
    return _recv_exact(s, n) if n else b""


class ExtCamClient(threading.Thread):
    def __init__(self, addr: str = "127.0.0.1:5700"):
        super().__init__(daemon=True)
        host, port = addr.rsplit(":", 1) if ":" in addr else (addr, "5700")
        self.addr = (host, int(port))
        self._lock = threading.Lock()
        self._msg: ExtCamMsg | None = None
        self._seq_taken = 0
        self.n_rx = 0
        self.connected = False
        self._halt = threading.Event()

    def run(self):
        backoff = 0.5
        while not self._halt.is_set():
            try:
                with socket.create_connection(self.addr, timeout=5.0) as s:
                    s.settimeout(10.0)
                    self.connected = True; backoff = 0.5
                    while not self._halt.is_set():
                        if _recv_exact(s, 4) != MAGIC:
                            raise ConnectionError("bad magic")
                        h = json.loads(_recv_block(s))
                        g, cl, j, dp = _recv_block(s), _recv_block(s), _recv_block(s), _recv_block(s)
                        grid = np.frombuffer(zlib.decompress(g), np.float16).astype(np.float32).reshape(h["grid"]["shape"]) if g else None
                        cloud = np.frombuffer(cl, np.float16).astype(np.float32).reshape(-1, 3) if cl else None
                        m = ExtCamMsg(h["t"], h["seq"], (np.array(h["T_box_cam"]) if h.get("T_box_cam") is not None else None), np.array(h["K_rgb"]), tuple(h["rgb_wh"]), h.get("slab"),
                                      grid, cloud, j or None, dp or None, bool(h.get("levelled")), float(h.get("proc_ms", 0)), h.get("pose_info", ""), time.time())
                        with self._lock:
                            self._msg = m; self.n_rx += 1
            except (OSError, ConnectionError, ValueError) as e:
                self.connected = False
                if self._halt.is_set():
                    break
                time.sleep(backoff); backoff = min(backoff * 2, 3.0)

    def latest(self):
        with self._lock:
            return self._msg

    def take(self):
        """Newest message if not taken before, else None."""
        with self._lock:
            if self._msg is None or self.n_rx == self._seq_taken:
                return None
            self._seq_taken = self.n_rx
            return self._msg

    def stop(self):
        self._halt.set()

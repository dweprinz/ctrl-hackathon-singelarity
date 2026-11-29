"""Perception for the harness: what the planner is allowed to know about the world.

The planner only ever sees these dicts, never simulator internals. Today they come from the
simulator (PrivilegedPerception), with noise and dropouts sized like the vision pipeline we expect
(ArUco / depth box fit / slab.estimate on FoundationStereo or head-D435 depth). Later a
VisionPerception with the same three methods replaces it, on the robot and on recorded videos.

Frames: tray frame of the target tray. along = along the long side (+ = robot's right), across =
towards (-) / away from (+) the robot, both from the cavity centre. Heights relative to the rim top.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Protocol

import numpy as np



class Perception(Protocol):
    source: str

    def perceive_slab(self) -> dict: ...
    def measure_fill(self) -> dict: ...
    def look(self, view: str = "head") -> tuple[dict, bytes | None]: ...


@dataclass
class NoiseModel:
    """Error the vision pipeline is expected to have. Zero it for debugging, raise it for robustness tests."""
    pos_cm: float = 1.0
    yaw_deg: float = 2.0
    height_cm: float = 0.5
    dropout: float = 0.05  # chance a perceive call reports "not visible"
    latency_s: float = 0.0  # reported only; the sim does not wait

    @classmethod
    def off(cls) -> "NoiseModel":
        return cls(0, 0, 0, 0, 0)


class PrivilegedPerception:
    """Reads the simulator's true state and reports it the way a camera pipeline would."""

    source = "privileged_sim"

    def __init__(self, sim, noise: NoiseModel | None = None, seed: int = 0):
        self.sim = sim  # sim.tnijdam_primitives.TnijdamPrimitives
        self.noise = noise or NoiseModel()
        self.rng = np.random.default_rng(seed)

    # -- helpers ---------------------------------------------------------------------------------
    def _n(self, sigma: float) -> float:
        return float(self.rng.normal(0, sigma)) if sigma else 0.0

    def _slab_geoms(self) -> list[int]:
        if not hasattr(self, "_geoms"):
            m, slab = self.sim.robot.model, self.sim.slab_id

            def under_slab(b):
                while b:
                    if b == slab:
                        return True
                    b = m.body_parentid[b]
                return False
            self._geoms = [g for g in range(m.ngeom) if under_slab(m.geom_bodyid[g])]
        return self._geoms

    def _edge_heights_cm(self) -> dict:
        """Highest point of the slab's top surface per side (near/far/left/right), above the rim top."""
        sim, d = self.sim, self.sim.robot.data
        rim = sim.cfg.rim_height
        L, W = sim.dims["inner_length"], sim.dims["inner_width"]
        out = {"near": -np.inf, "far": -np.inf, "left": -np.inf, "right": -np.inf}
        for gid in self._slab_geoms():
            h = sim.robot.model.geom_size[gid]
            R = d.geom_xmat[gid].reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        p = d.geom_xpos[gid] + R @ np.array([sx * h[0], sy * h[1], sz * h[2]])
                        across, leftward = (p[:2] - sim.tray_centre) @ sim.tray_rotation
                        along = -leftward
                        z = (p[2] - rim) * 100
                        if across < -W / 4:
                            out["near"] = max(out["near"], z)
                        if across > W / 4:
                            out["far"] = max(out["far"], z)
                        if along < -L / 4:
                            out["left"] = max(out["left"], z)
                        if along > L / 4:
                            out["right"] = max(out["right"], z)
        return {k: (round(v, 1) if np.isfinite(v) else None) for k, v in out.items()}

    # -- tools -----------------------------------------------------------------------------------
    def perceive_slab(self) -> dict:
        if self.rng.random() < self.noise.dropout:
            return {"visible": False, "reason": "slab not detected in this frame; try again or look()",
                    "source": self.source}
        p = self.sim.pose()
        n = self.noise
        return {
            "visible": True,
            "along_cm": round(p["along_cm"] + self._n(n.pos_cm), 1),
            "across_cm": round(p["across_cm"] + self._n(n.pos_cm), 1),
            "yaw_deg": round(p["yaw_deg"] + self._n(n.yaw_deg), 1),
            "top_above_rim_cm": round(max(v for v in self._edge_heights_cm().values() if v is not None)
                                      + self._n(n.height_cm), 1),
            "confidence": round(float(np.clip(0.95 - 0.1 * abs(self._n(1)), 0.5, 0.99)), 2),
            "sigma": {"pos_cm": n.pos_cm, "yaw_deg": n.yaw_deg, "height_cm": n.height_cm},
            "source": self.source,
        }

    def measure_fill(self) -> dict:
        p = self.sim.pose()
        L, W = self.sim.dims["inner_length"] * 100, self.sim.dims["inner_width"] * 100
        # overlap of the slab footprint with the cavity, small-angle approximation
        yaw = np.radians(abs(p["yaw_deg"]))
        eff_L = L * np.cos(yaw) + W * np.sin(yaw)
        eff_W = W * np.cos(yaw) + L * np.sin(yaw)
        overlap = max(0.0, (L - abs(p["along_cm"]) - max(0, eff_L - L) / 2)) * \
            max(0.0, (W - abs(p["across_cm"]) - max(0, eff_W - W) / 2))
        edges = {k: (None if v is None else round(v + self._n(self.noise.height_cm), 1))
                 for k, v in self._edge_heights_cm().items()}
        proud = max((v for v in edges.values() if v is not None), default=0.0)
        inside = float(np.clip(overlap / (L * W), 0, 1))
        seated = inside > 0.97 and proud < 1.0
        return {"inside_frac": round(inside, 3), "max_proud_cm": round(proud, 1), "edge_proud_cm": edges,
                "seated": bool(seated), "source": self.source}

    def look(self, view: str = "head") -> tuple[dict, bytes | None]:
        cams = {"head": dict(distance=1.5, azimuth=0, elevation=-60),     # roughly the robot's own view
                "overview": dict(distance=2.6, azimuth=200, elevation=-35)}
        cam = cams.get(view, cams["head"])
        buf = io.BytesIO()
        self.sim.snapshot(buf, width=640, height=480, **cam)
        return {"view": view, "width": 640, "height": 480, "source": self.source}, buf.getvalue()


class JakobPerception:
    """Live perception backed by Jakob's deployment/g1 Robot + WorldModel (obs.slab, obs.world_xyyaw)."""

    source = "jakob_worldmodel"

    def __init__(self, robot, cavity_length_cm: float = 121.0, cavity_width_cm: float = 51.75):
        self.robot = robot
        self.L = cavity_length_cm
        self.W = cavity_width_cm

    def _obs(self):
        return self.robot.observe()

    def perceive_slab(self) -> dict:
        s = self._obs().slab
        if not s:
            return {"visible": False, "reason": "world model has no slab estimate yet", "source": self.source}
        sig = s.get("sigma") or {}
        return {
            "visible": True,
            "along_cm": round(float(s["dx"]) * 100.0, 1),
            "across_cm": round(float(s["dy"]) * 100.0, 1),
            "yaw_deg": round(float(np.degrees(s["yaw"])), 1),
            "top_above_rim_cm": round(float(s["top"]) * 100.0, 1),
            "in_tray": bool(s.get("in_tray", False)),
            "sources": s.get("sources", []),
            "sigma": {
                "pos_cm": round(float(sig.get("dx", 0.015)) * 100.0, 2),
                "yaw_deg": round(float(np.degrees(sig.get("yaw", 0.035))), 2),
                "height_cm": round(float(sig.get("top", 0.008)) * 100.0, 2),
            },
            "source": self.source,
        }

    def measure_fill(self) -> dict:
        s = self._obs().slab
        if not s:
            return {"inside_frac": 0.0, "max_proud_cm": None, "edge_proud_cm": {},
                    "seated": False, "source": self.source}
        along_cm, across_cm = float(s["dx"]) * 100.0, float(s["dy"]) * 100.0
        yaw = abs(float(s["yaw"]))
        eff_L = self.L * np.cos(yaw) + self.W * np.sin(yaw)
        eff_W = self.W * np.cos(yaw) + self.L * np.sin(yaw)
        overlap = max(0.0, (self.L - abs(along_cm) - max(0.0, eff_L - self.L) / 2)) * \
            max(0.0, (self.W - abs(across_cm) - max(0.0, eff_W - self.W) / 2))
        inside = float(np.clip(overlap / (self.L * self.W), 0.0, 1.0))
        top_cm = float(s["top"]) * 100.0
        tu, tv = float(s.get("tilt_u", 0.0)), float(s.get("tilt_v", 0.0))
        edges = {
            "near": round(top_cm - tv * (self.W / 2), 1),
            "far": round(top_cm + tv * (self.W / 2), 1),
            "left": round(top_cm - tu * (self.L / 2), 1),
            "right": round(top_cm + tu * (self.L / 2), 1),
        }
        proud = max(edges.values())
        seated = inside > 0.97 and proud < 1.0
        return {"inside_frac": round(inside, 3), "max_proud_cm": round(proud, 1), "edge_proud_cm": edges,
                "seated": bool(seated), "source": self.source}

    def look(self, view: str = "head") -> tuple[dict, bytes | None]:
        rgb = self._obs().rgb
        if rgb is None:
            return {"view": view, "visible": False, "source": self.source}, None
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        h, w = rgb.shape[:2]
        return {"view": view, "width": w, "height": h, "source": self.source}, buf.getvalue()


def image_block(png: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(png).decode()}}

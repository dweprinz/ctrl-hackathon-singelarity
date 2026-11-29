"""Map Jakob's box detection (deployment/g1/) onto Thijmen's long-side tray frame."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from press import TRAY


@dataclass(frozen=True)
class TrayPlacement:
    standoff: float = 0.20
    shift: float = 0.0
    yaw_deg: float = 0.0
    rim_height: float = 0.798
    source: str = "simulation_nominal"

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "TrayPlacement":
        if snapshot.get("fix_fresh") is not True:
            raise ValueError("Box placement requires a fresh robot localization fix")
        box = np.asarray(snapshot.get("box_world"), dtype=float)
        robot = np.asarray(snapshot.get("world_xyyaw"), dtype=float)
        rim = float(snapshot.get("rim_height_m", 0.798))
        if (box.shape != (3,) or robot.shape != (3,)
                or not np.isfinite([*box, *robot, rim]).all() or rim <= 0):
            raise ValueError("Expected finite box and robot [x, y, yaw radians] poses and positive rim height")
        # Jakob's box frame (config/tags_box.json): +x along near long edge, +y into the tray.
        along = np.array([np.cos(box[2]), np.sin(box[2])])
        inward = np.array([-along[1], along[0]])
        near_middle = box[:2] + TRAY["outer_length"] / 2 * along
        forward = np.array([np.cos(robot[2]), np.sin(robot[2])])
        left = np.array([-forward[1], forward[0]])
        offset = near_middle - robot[:2]
        if offset @ inward <= 0 or forward @ inward <= 0:
            raise ValueError("Expected the robot outside and facing the box's near long side")
        yaw = np.arctan2(inward @ left, inward @ forward)
        return cls(float(offset @ forward), float(offset @ left), float(np.degrees(yaw)),
                   rim, "jakob_world_snapshot")

    @classmethod
    def load(cls, path: str | Path | None) -> "TrayPlacement":
        return cls.from_snapshot(json.loads(Path(path).read_text())) if path else cls()

    def press_args(self) -> tuple[str, ...]:
        if self.source == "simulation_nominal":
            return ()
        return ("--standoff", str(self.standoff), "--shift", str(self.shift),
                "--yaw-deg", str(self.yaw_deg), "--rim-height", str(self.rim_height))


def snapshot_from_observation(robot, obs, rim_height_m: float = 0.798) -> dict:
    """Build a box-placement snapshot from Jakob's deployment/g1 Robot.observe()."""
    return {
        "box_world": list(robot.box_world),
        "world_xyyaw": list(obs.world_xyyaw) if obs.world_xyyaw is not None else None,
        "fix_fresh": bool(obs.fix_fresh),
        "rim_height_m": rim_height_m,
    }

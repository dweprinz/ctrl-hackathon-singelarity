"""Move the G1's left palm to a target in the organizers' MuJoCo model."""

import argparse
from collections import deque
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


ARM = (
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
)
DEFAULT_TARGET = (0.40, 0.25, 1.05)
REACH_SECONDS = 4.0
TOLERANCE = 0.01


def model_directory(value):
    if value:
        candidates = [Path(value).expanduser().resolve()]
    else:
        repo = Path(__file__).resolve().parents[1]
        candidates = [
            parent / "ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq"
            for parent in (repo.parent, repo.parent.parent)
        ]
    for candidate in candidates:
        if (candidate / "g1_inspire_dfq.xml").is_file():
            return candidate
    raise FileNotFoundError(
        "Robot model not found. Pass --model-dir with the organizers' "
        "insulate-the-wall/inspire-hand-dfq directory."
    )


def load_model(directory):
    # Build a scene in memory; leave the organizers' files untouched.
    root = ET.parse(directory / "g1_inspire_dfq.xml").getroot()
    root.find("compiler").set("meshdir", str(directory))
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 -1 3", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05",
                  rgba="0.22 0.25 0.30 1")
    palm = world.find(".//body[@name='L_hand_base_link']")
    ET.SubElement(palm, "site", name="palm", pos="0 -0.075 0", size="0.012",
                  rgba="0.1 0.8 1 1")
    target = ET.SubElement(world, "body", name="target", mocap="true", pos="0 0 1")
    ET.SubElement(target, "geom", name="target_marker", type="sphere", size="0.028",
                  contype="0", conaffinity="0", rgba="1 0.55 0.1 0.7")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Reach:
    def __init__(self, model, target):
        self.model = model
        self.data = mujoco.MjData(model)
        self.ik_data = mujoco.MjData(model)
        self.actuators = np.array([model.actuator(name).id for name in ARM])
        self.joints = model.actuator_trnid[self.actuators, 0]
        self.qpos = model.jnt_qposadr[self.joints]
        self.dofs = model.jnt_dofadr[self.joints]
        self.limits = model.jnt_range[self.joints]
        self.site = model.site("palm").id
        self.marker = model.geom("target_marker").id
        self.mocap = model.body("target").mocapid[0]
        self.jacobian = np.zeros((3, model.nv))
        self.target = np.array(target, dtype=float)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # Slightly bend the elbow to start away from a straight-arm singularity.
        self.data.qpos[self.qpos[3]] = 0.4
        self.data.ctrl[self.actuators] = self.data.qpos[self.qpos]
        mujoco.mj_forward(self.model, self.data)
        self.retarget(self.target)

    def solve(self):
        self.ik_data.qpos[:] = self.data.qpos
        for _ in range(200):
            mujoco.mj_forward(self.model, self.ik_data)
            error = self.target - self.ik_data.site_xpos[self.site]
            if np.linalg.norm(error) < 0.0005:
                break
            mujoco.mj_jacSite(self.model, self.ik_data, self.jacobian, None, self.site)
            jac = self.jacobian[:, self.dofs]
            # Damped least squares limits sensitivity near singular poses.
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.0025 * np.eye(3), error)
            step *= min(1.0, 0.12 / max(np.linalg.norm(step), 1e-9))
            self.ik_data.qpos[self.qpos] = np.clip(
                self.ik_data.qpos[self.qpos] + step,
                self.limits[:, 0] + 0.01, self.limits[:, 1] - 0.01,
            )
        mujoco.mj_forward(self.model, self.ik_data)
        residual = np.linalg.norm(self.target - self.ik_data.site_xpos[self.site])
        return self.ik_data.qpos[self.qpos].copy(), residual

    def retarget(self, target):
        self.target = np.array(target, dtype=float)
        self.data.mocap_pos[self.mocap] = self.target
        mujoco.mj_forward(self.model, self.data)
        self.start = self.data.ctrl[self.actuators].copy()
        self.goal, residual = self.solve()
        self.started = self.data.time
        self.reported = False
        print(f"Target {self.target.round(3)} m | IK residual {residual * 1000:.1f} mm",
              flush=True)
        if residual > TOLERANCE:
            print("Target may be outside this arm's reach; moving to the closest solved pose.",
                  flush=True)

    def error(self):
        return float(np.linalg.norm(self.target - self.data.site_xpos[self.site]))

    def step(self):
        elapsed = self.data.time - self.started
        fraction = np.clip(elapsed / REACH_SECONDS, 0, 1)
        blend = fraction ** 3 * (10 - 15 * fraction + 6 * fraction ** 2)
        self.data.ctrl[self.actuators] = self.start + blend * (self.goal - self.start)
        # Compensate gravity so the estimated position servos can hold their targets.
        self.data.qfrc_applied[:] = self.data.qfrc_bias
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        reached = self.error() < TOLERANCE
        self.model.geom_rgba[self.marker] = (
            (0.15, 0.9, 0.35, 0.7) if reached else (1, 0.55, 0.1, 0.7)
        )
        if elapsed >= REACH_SECONDS + 1 and not self.reported:
            print(f"Palm-to-target distance: {self.error() * 1000:.1f} mm", flush=True)
            self.reported = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Organizers' inspire-hand-dfq directory")
    parser.add_argument("--target", type=float, nargs=3, default=DEFAULT_TARGET,
                        metavar=("X", "Y", "Z"), help="World coordinates in metres")
    parser.add_argument("--headless", action="store_true", help="Check the reach without a window")
    args = parser.parse_args()
    if not np.isfinite(args.target).all():
        parser.error("Target coordinates must be finite")
    try:
        model = load_model(model_directory(args.model_dir))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    reach = Reach(model, args.target)
    if args.headless:
        for _ in range(round((REACH_SECONDS + 2) / model.opt.timestep)):
            reach.step()
        valid = np.isfinite(reach.data.qpos).all() and np.isfinite(reach.data.qvel).all()
        warnings = int(reach.data.warning.number.sum())
        print(f"Final error: {reach.error() * 1000:.1f} mm | Warnings: {warnings}")
        return 0 if valid and warnings == 0 and reach.error() < TOLERANCE else 1

    import mujoco.viewer

    keys = deque()
    offsets = {
        ord("W"): (0.03, 0, 0), ord("S"): (-0.03, 0, 0),
        ord("A"): (0, 0.03, 0), ord("D"): (0, -0.03, 0),
        ord("Q"): (0, 0, 0.03), ord("E"): (0, 0, -0.03),
    }
    print("Click the viewer first. W/S: forward/back | A/D: left/right | Q/E: up/down",
          "\nR: reset | Space: pause | Orange: target | Green: within 1 cm | Cyan: palm",
          flush=True)
    paused = False
    with mujoco.viewer.launch_passive(model, reach.data, key_callback=keys.append) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0.15, 0, 1.0)
            viewer.cam.distance = 2.3
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -15
        while viewer.is_running():
            start = time.monotonic()
            with viewer.lock():
                while keys:
                    key = keys.popleft()
                    if key in offsets:
                        reach.retarget(reach.target + offsets[key])
                    elif key == ord("R"):
                        reach.target = np.array(args.target, dtype=float)
                        reach.reset()
                    elif key == ord(" "):
                        paused = not paused
                if not paused:
                    for _ in range(10):
                        reach.step()
            viewer.sync()
            time.sleep(max(0, 10 * model.opt.timestep - (time.monotonic() - start)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

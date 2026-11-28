"""Shared G1 model assembly, contact geometry and MuJoCo viewer."""

from collections import deque
from itertools import product
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .reach_demo import ARM


SIDES = (("L", "left", 3), ("R", "right", 9))
RIM = 0.798
TURN = np.pi / 2
BOX_CORNERS = np.array(list(product((-1, 1), repeat=3)))
BOTTOM_CORNERS = BOX_CORNERS[BOX_CORNERS[:, 2] < 0]


def add_robot(scene, directory):
    """Add the fixed G1, hand sites and position actuators to a panel scene."""
    world = scene.find("worldbody")
    ET.SubElement(
        world, "light", directional="true", dir="-.6 .3 -.8", diffuse=".55 .55 .55", castshadow="false"
    )
    world.find("geom[@name='floor']").set("size", "0 0 .1")
    robot = ET.parse(directory / "g1_inspire_dfq.xml").getroot()
    for mesh in robot.findall("asset/mesh"):
        mesh.set("file", str(directory / mesh.get("file")))
        scene.find("asset").append(mesh)
    pelvis = robot.find("worldbody/body[@name='pelvis']")
    for geom in pelvis.iter("geom"):
        if geom.get("contype") != "0":
            # Use the organizer collision shapes against the scene, skip self-collision.
            geom.set("contype", "4")
            geom.set("conaffinity", "3")
            if geom.get("mesh"):
                geom.set("group", "3")
    scene.find("worldbody").append(pelvis)
    scene.find("equality").extend(robot.find("equality"))
    scene.append(robot.find("actuator"))
    for motor in scene.findall("actuator/position"):
        if motor.get("name").startswith(
            (
                "waist_",
                "left_shoulder",
                "right_shoulder",
                "left_wrist",
                "right_wrist",
                "left_elbow",
                "right_elbow",
            )
        ):
            motor.set("kp", "500")
            motor.set("kv", "15")
    for prefix, _, _ in SIDES:
        hand = pelvis.find(f".//body[@name='{prefix}_hand_base_link']")
        ET.SubElement(hand, "site", name=f"{prefix}_palm", pos="0 -.09 0", size=".004", rgba="0 0 0 0")


class G1Scene:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.ik = mujoco.MjData(model)
        self.jac_pos = np.zeros((3, model.nv))
        self.jac_rot = np.zeros_like(self.jac_pos)
        self.arm = [
            np.array([model.actuator(n.replace("left", side)).id for n in ARM]) for _, side, _ in SIDES
        ]
        self.joints = model.actuator_trnid[:, 0]
        self.qpos_addresses = model.jnt_qposadr[self.joints]
        self.palms = [model.site(f"{p}_palm").id for p, _, _ in SIDES]
        self.hand_geoms = []
        for p, _, _ in SIDES:
            self.hand_geoms.append(
                {g for g, b in enumerate(model.geom_bodyid) if model.body(b).name.startswith(p + "_")}
            )
        self.slab_geoms = {
            g
            for g, b in enumerate(model.geom_bodyid)
            if model.body(b).name.startswith(("pad_", "section_")) or model.body(b).name == "slab"
        }
        self.bases = sorted(g for g in self.slab_geoms if model.geom(g).name.startswith("base_"))
        self.robot_dofs = np.flatnonzero(model.dof_bodyid >= model.body("pelvis").id)
        self.yaw = model.actuator("waist_yaw").id
        self.pitch = model.actuator("waist_pitch").id
        self.fingers = [i for i in range(model.nu) if model.actuator(i).name.startswith(("L_", "R_"))]

    def solve_palm(self, side, target, orientation):
        model, ik = self.model, self.ik
        arm, site = self.arm[side], self.palms[side]
        joints = self.joints[arm]
        q, dofs = self.qpos_addresses[arm], model.jnt_dofadr[joints]
        lo, hi = model.jnt_range[joints].T
        for _ in range(25):
            mujoco.mj_kinematics(model, ik)
            mujoco.mj_comPos(model, ik)
            quat, angle = np.empty(4), np.empty(3)
            rotation = orientation @ ik.site_xmat[site].reshape(3, 3).T
            mujoco.mju_mat2Quat(quat, rotation.ravel())
            mujoco.mju_quat2Vel(angle, quat, 1.0)
            error = np.r_[target - ik.site_xpos[site], 0.15 * angle]
            if np.linalg.norm(error) < 0.0003:
                break
            mujoco.mj_jacSite(model, ik, self.jac_pos, self.jac_rot, site)
            jacobian = np.vstack((self.jac_pos[:, dofs], 0.15 * self.jac_rot[:, dofs]))
            # Re-solve using the remaining joints when a step hits an angular limit.
            free = np.ones(len(arm), dtype=bool)
            for _ in arm:
                jac = jacobian[:, free]
                delta = np.zeros(len(arm))
                delta[free] = jac.T @ np.linalg.solve(jac @ jac.T + 0.00008 * np.eye(6), error)
                blocked = ((ik.qpos[q] < lo + 0.0001) & (delta < 0)) | (
                    (ik.qpos[q] > hi - 0.0001) & (delta > 0)
                )
                if not blocked.any():
                    break
                free[blocked] = False
            if np.linalg.norm(delta) < 1e-7:
                break
            ik.qpos[q] = np.clip(ik.qpos[q] + delta * min(1.0, 0.18 / max(abs(delta))), lo, hi)

    def touching(self):
        contacts = [(c.geom1, c.geom2) for c in self.data.contact]
        return [
            any(
                (a in hand and b in self.slab_geoms) or (b in hand and a in self.slab_geoms)
                for a, b in contacts
            )
            for hand in self.hand_geoms
        ]

    def corners(self, geoms, signs):
        model, data = self.model, self.data
        return np.concatenate(
            [
                data.geom_xpos[g] + (signs * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T
                for g in geoms
            ]
        )

    def check_seating(self, panel="panel_1"):
        """Check every collision box in the receiving tray frame, including bent ends."""
        model, data = self.model, self.data
        tray = data.body(panel)
        rotation = tray.xmat.reshape(3, 3)
        corners = (self.corners(sorted(self.slab_geoms), BOX_CORNERS) - tray.xpos) @ rotation
        bottoms = (self.corners(self.bases, BOTTOM_CORNERS) - tray.xpos) @ rotation
        backing = model.geom(f"{panel}_backing")
        floor = backing.pos[2] + backing.size[2]
        length_rail = model.geom(f"{panel}_end_rail_1")
        width_rail = model.geom(f"{panel}_long_rail_1")
        opening = np.array(
            [length_rail.pos[0] - length_rail.size[0], width_rail.pos[1] - width_rail.size[1]]
        )
        rim = width_rail.pos[2] + width_rail.size[2]
        supported = any(
            backing.id in c.geom and any(g in self.slab_geoms for g in c.geom) for c in data.contact
        )
        base_error = np.max(np.abs(bottoms[:, 2] - floor))
        seated = (
            supported
            and base_error < 0.002
            and np.all(np.abs(corners[:, :2]) <= opening + 0.0005)
            and corners[:, 2].max() < rim + 0.002
        )
        return seated, base_error


def run_demo(sim, headless, duration, title, lookat, camera):
    if headless:
        while sim.data.time < duration and not sim.failure and not getattr(sim, "done", False):
            sim.step()
        return int(not sim.report())
    import mujoco.viewer as viewer

    keys = deque()
    print(f"{title}. Press R to replay.", flush=True)
    with viewer.launch_passive(sim.model, sim.data, key_callback=keys.append) as window:
        window.cam.lookat[:] = lookat
        window.cam.distance, window.cam.azimuth, window.cam.elevation = camera
        while window.is_running():
            start = time.monotonic()
            with window.lock():
                while keys:
                    if keys.popleft() == ord("R"):
                        sim.reset()
                if not sim.failure and sim.data.time < duration and not getattr(sim, "done", False):
                    sim.step()
                    if sim.failure or sim.data.time >= duration or getattr(sim, "done", False):
                        sim.report()
            window.sync()
            time.sleep(max(0, 0.01 - time.monotonic() + start))
    return 0

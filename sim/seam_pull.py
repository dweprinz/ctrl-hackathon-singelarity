"""Pull a bridging slab across the shared long rim toward the G1."""

import argparse
from copy import deepcopy
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .g1_scene import G1Scene, RIM, add_robot, run_demo
from .panel_scene import ASSETS, SLAB_TRAY_FRICTION, scene_xml, vec
from .reach_demo import model_directory

TARGET = "panel_2"
BATT_FRICTION = 0.8  # Provisional sliding coefficient on installed insulation.
DURATION = 7.0
LOOKAT = (0.0, 0.12, 0.72)
CAMERA = (2.9, 150, -35)


def add_installed_slab(scene, height_in_tray, friction):
    """A seated batt has a supported base and the same compressible surface cells."""
    world = scene.find("worldbody")
    fill = deepcopy(world.find("body[@name='slab']"))
    fill.remove(fill.find("freejoint"))
    fill.set("pos", vec((0, 0, height_in_tray)))
    for section in fill.iter("body"):
        for hinge in section.findall("joint[@type='hinge']"):
            section.remove(hinge)
    for node in fill.iter():
        if node.get("name"):
            node.set("name", "installed_" + node.get("name"))
        if node.tag == "geom":
            # Contacts with the loose slab and robot. The backing supports the fixed base.
            node.set("priority", "1")
            node.set("friction", f"{friction} .01 .001")
            node.set("contype", "8")
            node.set("conaffinity", "6")
    world.find("body[@name='panel_1']").append(fill)
    skins = scene.find("deformable")
    skin = deepcopy(skins.find("skin[@name='slab_surface']"))
    skin.set("name", "installed_surface")
    for bone in skin.findall("bone"):
        bone.set("body", "installed_" + bone.get("body"))
    skins.append(skin)


def build(directory, *, slab_model="biaxial", wood_friction=SLAB_TRAY_FRICTION,
          batt_friction=BATT_FRICTION):
    if not np.isfinite(batt_friction) or batt_friction <= 0:
        raise ValueError("Batt friction must be positive and finite")
    xml = scene_xml(RIM, adjacent=True, slab_model=slab_model, slab_tray_friction=wood_friction)
    world = xml.find("worldbody")
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    near_y = dims["outer_width"]
    slab = world.find("body[@name='slab']")
    half_depth = dims["cavity_depth"] / 2
    slab.set("pos", vec((0, 0, RIM + half_depth + 0.002)))
    world.find("body[@name='slab_handle']").set("pos", slab.get("pos"))
    add_installed_slab(xml, dims["outer_depth"] / 2 - half_depth, batt_friction)
    add_robot(xml, directory)
    pelvis = world.find("body[@name='pelvis']")
    height = float(pelvis.get("pos").split()[2])
    pelvis.set("pos", vec((0, near_y + 0.18, height)))
    pelvis.set("quat", vec((np.sqrt(0.5), 0, 0, -np.sqrt(0.5))))
    return mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class SeamPull(G1Scene):
    def __init__(self, model, action):
        super().__init__(model)
        self.action = action
        self.rail = model.geom(f"{TARGET}_end_rail_-1")
        self.backing = model.geom(f"{TARGET}_backing").id
        self.seam_rails = {model.geom("panel_1_long_rail_1").id,
                           model.geom("panel_2_long_rail_-1").id}
        self.installed_pads = {g for g in range(model.ngeom)
                               if model.geom(g).name.startswith("installed_pad_surface")}
        # Mirrored arms in the robot frame. World +Y is toward the robot.
        q = self.ik.qpos
        q[self.qpos_addresses[self.pitch]] = 0.44
        q[self.qpos_addresses[self.arm[1]]] = [-0.6, -0.2, 0, 1.3, 0, 0, 0]
        robot_frame = np.array([[0., 1, 0], [-1, 0, 0], [0, 0, 1]])
        palm_down = np.array([[0., -1, 0], [0, 0, -1], [1, 0, 0]])
        angle = 0.7
        c, s = np.cos(angle), np.sin(angle)
        wrist_roll = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        self.poses = []
        for y, z in ((0.32, 1.04), (0.17, 0.97), (0.155, 0.88),
                     (0.24, 0.882), (0.38, 0.863), (0.47, 0.835),
                     (0.47, 1.02), (0.32, 1.04)):
            self.solve_palm(1, [-0.24, y, z], robot_frame @ wrist_roll @ palm_down)
            right = q[self.qpos_addresses[self.arm[1]]]
            q[self.qpos_addresses[self.arm[0]]] = right * [1, -1, -1, 1, -1, 1, -1]
            self.poses.append(q[self.qpos_addresses].copy())
        self.times = (1.0, 1.6, 2.2, 2.9, 3.9, 4.5, 5.3, 6.0)
        self.reset()

    def reset(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.ctrl[:] = self.poses[0]
        d.qpos[self.qpos_addresses] = d.ctrl
        mujoco.mj_forward(m, d)
        self.start_error = self.center_error()
        self.failure = None
        self.done = False
        self.bilateral = 0.0
        self.held = True

    def center_error(self):
        return self.data.body(TARGET).xpos[1] - self.data.subtree_com[self.model.body("slab").id, 1]

    def supported_across_seam(self):
        partners = {g for contact in self.data.contact if contact.dist <= 0
                    and any(i in self.slab_geoms for i in contact.geom) for g in contact.geom}
        return self.seam_rails <= partners and bool(self.installed_pads & partners)

    def step(self):
        d, m = self.data, self.model
        t = d.time
        if self.action == "pull" and self.times[0] <= t < self.times[-1]:
            i = np.searchsorted(self.times, t, side="right") - 1
            u = (t - self.times[i]) / (self.times[i + 1] - self.times[i])
            d.ctrl[:] = self.poses[i] + (u * u * (3 - 2 * u)) * (self.poses[i + 1] - self.poses[i])
        elif t >= self.times[-1]:
            d.ctrl[:] = self.poses[0]
        mujoco.mj_step(m, d, nstep=5)
        mujoco.mj_forward(m, d)
        touching = self.touching()
        if d.time < 1 and any(touching):
            self.failure = "Robot contacted slab during settling"
        if t < 1 <= d.time and not self.supported_across_seam():
            self.failure = "Expected support from the installed slab and shared rims"
        if all(touching):
            self.bilateral += 5 * m.opt.timestep
        if d.time >= self.times[-1]:
            self.held &= self.check_seating(TARGET)[0] and not any(touching)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            self.failure = "Unstable physics"
        self.done = d.time >= DURATION - 1e-6

    def report(self):
        if self.failure:
            raise RuntimeError(self.failure)
        error = self.center_error()
        print(f"{self.action}: pulled {(self.start_error-error)*100:.1f} cm toward G1, "
              f"{error*100:.1f} cm signed center error, {self.bilateral:.2f} s two-hand "
              f"contact, seated after release: {bool(self.held and self.done)}")
        return self.held and self.done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--watch", choices=("wait", "pull"))
    parser.add_argument("--wood-friction", type=float, default=SLAB_TRAY_FRICTION)
    parser.add_argument("--batt-friction", type=float, default=BATT_FRICTION)
    args = parser.parse_args()
    model = build(model_directory(args.model_dir), wood_friction=args.wood_friction,
                  batt_friction=args.batt_friction)
    if args.watch:
        run_demo(SeamPull(model, args.watch), False, DURATION, "Across-seam pull", LOOKAT, CAMERA)
    else:
        for action in ("wait", "pull"):
            sim = SeamPull(model, action)
            while not sim.done and not sim.failure:
                sim.step()
            sim.report()


if __name__ == "__main__":
    main()

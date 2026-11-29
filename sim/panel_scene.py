"""Explore measured, movable wall trays and a separate insulation slab."""

import argparse
from collections import deque
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .flexible_slab import add_flexible_slab


ASSETS = Path(__file__).resolve().parents[1] / "assets/panels"


# Measured static friction coefficient from 54 deg timber-rail tilt slip test: tan(54 deg) = 1.376.
SLAB_TRAY_FRICTION = 1.38


def vec(values):
    return " ".join(str(float(x)) for x in values)


def add_photo_material(asset, name):
    if asset.find(f"material[@name='{name}']") is None:
        ET.SubElement(asset, "texture", name=name, type="2d", file=str(ASSETS / f"{name}.png"))
        ET.SubElement(asset, "material", name=name, texture=name, texuniform="false", specular=".08")


def add_tray_mesh_assets(asset):
    for name in ("timber", "osb"):
        add_photo_material(asset, name)
        mesh = f"tray_{name}"
        if asset.find(f"mesh[@name='{mesh}']") is None:
            ET.SubElement(asset, "mesh", name=mesh, file=str(ASSETS / f"{mesh}.obj"))


def add_tray_meshes(body, **pose):
    for material in ("timber", "osb"):
        ET.SubElement(body, "geom", type="mesh", mesh=f"tray_{material}", material=material,
                      contype="0", conaffinity="0", density="0", group="1", **pose)


def scene_xml(rim_height=.798, *, rigid=False, split_stands=False, adjacent=False, slab_tray_friction=SLAB_TRAY_FRICTION, slab_model="coupled-strips"):
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    root = ET.Element("mujoco", model="measured_insulation_trays")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=".002", integrator="implicitfast")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1600", offheight="1000")
    ET.SubElement(visual, "headlight", ambient=".25 .25 .25", diffuse=".4 .4 .4")
    asset = ET.SubElement(root, "asset")
    for name in ("timber", "osb", "insulation"):
        ET.SubElement(asset, "texture", name=name, type="2d", file=str(ASSETS / f"{name}.png"))
        ET.SubElement(asset, "material", name=name, texture=name, texuniform="false", specular=".08")
        mesh = f"tray_{name}" if name != "insulation" else name
        ET.SubElement(asset, "mesh", name=mesh, file=str(ASSETS / f"{mesh}.obj"))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -1 3", dir="0 0 -1", directional="true", diffuse=".3 .3 .3")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 .1", rgba=".15 .18 .20 1")
    table_top = rim_height - dims["outer_depth"]
    stations = (-.53, .53) if split_stands else (-.33375, .33375)
    if adjacent:
        if split_stands:
            raise ValueError("Adjacent trays use a shared stand")
        spacing = dims["outer_width"] / 2
        stations = (-spacing, spacing)
    for index, station in enumerate(stations if split_stands else (0,)):
        half_width = dims["outer_width"] / 2 if split_stands else .7
        ET.SubElement(world, "geom", name=f"stand_{index}" if split_stands else "stand",
                      type="box", pos=vec((0, station, table_top - .025)),
                      size=vec((.67 if split_stands else .71, half_width, .025)), rgba=".17 .21 .25 1")
        leg_y = half_width - (.04 if split_stands else .14)
        for x in (-.58, .58):
            for dy in (-leg_y, leg_y):
                ET.SubElement(world, "geom", type="box", pos=vec((x, station + dy, (table_top - .05) / 2)),
                              size=vec((.025, .025, (table_top - .05) / 2)), rgba=".15 .18 .2 1")
    equality = ET.SubElement(root, "equality")
    centers = []
    for i, y in enumerate(stations):
        name = f"panel_{i + 1}"
        center = (0, y, rim_height - dims["outer_depth"] / 2)
        centers.append(center)
        body = ET.SubElement(world, "body", name=name, pos=vec(center))
        ET.SubElement(body, "freejoint", name=f"{name}_free")
        for material in ("timber", "osb"):
            ET.SubElement(body, "geom", type="mesh", mesh=f"tray_{material}", material=material,
                          contype="0", conaffinity="0", density="0", group="1")
        for part in dims["components"]:
            density = 650 if part["material"] == "osb" else 450
            ET.SubElement(body, "geom", name=f"{name}_{part['name']}", type="box",
                          pos=vec(part["center"]), size=vec(np.array(part["size"]) / 2),
                          density=str(density), rgba="0 0 0 0", group="3",
                          friction=".7 .01 .001", solref=".01 1")
        ET.SubElement(body, "site", name=f"{name}_center", size=".008", rgba=".1 .8 1 1")
        target = ET.SubElement(world, "body", name=f"{name}_handle", pos=vec(center), mocap="true")
        ET.SubElement(target, "site", size=".001", rgba="0 0 0 0")
        ET.SubElement(equality, "weld", name=f"{name}_hold", body1=f"{name}_handle", body2=name,
                      relpose="0 0 0 1 0 0 0", active="true", solref=".01 1")
    slab_center = (0, centers[1][1], table_top + dims["backing_thickness"] + dims["cavity_depth"] / 2 + .004)
    slab = ET.SubElement(world, "body", name="slab", pos=vec(slab_center))
    ET.SubElement(slab, "freejoint", name="slab_free")
    if rigid:
        ET.SubElement(slab, "geom", type="mesh", mesh="insulation", material="insulation",
                      contype="0", conaffinity="0", density="0", group="1")
        slab_size = np.array((dims["inner_length"], dims["inner_width"], dims["cavity_depth"]))
        # Leave 2 mm clearance per side for the rigid proxy. Real insulation compresses.
        collision_size = slab_size - (.004, .004, 0)
        ET.SubElement(slab, "geom", name="slab_collision", type="box", size=vec(collision_size / 2),
                      mass=str(float(np.mean(dims["slab_mass_samples_kg"]))), rgba="0 0 0 0", group="3",
                      friction=".8 .01 .001", solref=".01 1")
    else:
        add_flexible_slab(slab, dims, ET.SubElement(root, "deformable"), slab_model=slab_model,
                          tendons=ET.SubElement(root, "tendon") if slab_model != "legacy" else None)
    ET.SubElement(world, "body", name="slab_handle", pos=vec(slab_center), mocap="true")
    ET.SubElement(equality, "weld", name="slab_hold", body1="slab_handle", body2="slab",
                  relpose="0 0 0 1 0 0 0", active="false", solref=".01 1")
    if not np.isfinite(slab_tray_friction) or slab_tray_friction <= 0:
        raise ValueError("Slab-tray friction must be finite and positive")
    # Pair-specific friction leaves finger grip and stand friction independent.
    contacts = ET.SubElement(root, "contact")
    for i in (1, 2):
        for part in dims["components"]:
            for geom in slab.findall(".//geom[@type='box']"):
                ET.SubElement(contacts, "pair", geom1=f"panel_{i}_{part['name']}", geom2=geom.get("name"),
                              condim="3", solref=".01 1",
                              friction=f"{slab_tray_friction} {slab_tray_friction} .01 .001 .001")
    return root


def load_model(rim_height=.798, *, rigid=False, slab_tray_friction=SLAB_TRAY_FRICTION):
    root = scene_xml(rim_height, rigid=rigid, slab_tray_friction=slab_tray_friction)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Scene:
    names = ("panel_1", "panel_2", "slab")

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.selected = 0
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def held(self):
        return bool(self.data.eq_active[self.model.equality(self.names[self.selected] + "_hold").id])

    def hold(self, enabled):
        name = self.names[self.selected]
        body = self.model.body(name).id
        mocap = self.model.body(name + "_handle").mocapid[0]
        if enabled:
            # Align the handle with the actual pose before attaching it.
            self.data.mocap_pos[mocap] = self.data.xpos[body]
            self.data.mocap_quat[mocap] = self.data.xquat[body]
        self.data.eq_active[self.model.equality(name + "_hold").id] = enabled

    def move(self, translation=(0, 0, 0), rotation=(0, 0, 0)):
        if not self.held():
            self.hold(True)
        mocap = self.model.body(self.names[self.selected] + "_handle").mocapid[0]
        self.data.mocap_pos[mocap] += translation
        rotation = np.array(rotation, dtype=float)
        angle = np.linalg.norm(rotation)
        if angle:
            delta, result = np.empty(4), np.empty(4)
            mujoco.mju_axisAngle2Quat(delta, rotation / angle, angle)
            mujoco.mju_mulQuat(result, delta, self.data.mocap_quat[mocap].copy())
            self.data.mocap_quat[mocap] = result

    def step(self):
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rim-height", type=float, default=.798, help="Initial top-rim height, metres (measured .798)")
    parser.add_argument("--headless", action="store_true", help="Simulate five seconds without a window")
    parser.add_argument("--rigid", action="store_true", help="Use the original rigid slab for comparison")
    parser.add_argument("--slab-tray-friction", type=float, default=SLAB_TRAY_FRICTION)
    args = parser.parse_args()
    if not np.isfinite(args.rim_height) or args.rim_height < .20:
        parser.error("Rim height must be finite and at least .20 m for the display stand")
    scene = Scene(load_model(args.rim_height, rigid=args.rigid, slab_tray_friction=args.slab_tray_friction))
    print("1/2: select tray | 3: select slab | WASD/QE: move | Arrows: tilt | Z/X: yaw",
          "\nH: hold/release | R: reset | Space: pause. Lift an object before tilting it.", flush=True)
    print("Tray and slab dimensions confirmed. Slab mass uses the sample mean. Stand shape, timber densities and friction are estimates.", flush=True)
    if args.headless:
        for _ in range(2500):
            scene.step()
        valid = np.isfinite(scene.data.qpos).all() and np.isfinite(scene.data.qvel).all()
        warnings = int(scene.data.warning.number.sum())
        print(f"Finite: {valid} | Warnings: {warnings} | Slab center: {scene.data.body('slab').xpos.round(4)}")
        return 0 if valid and warnings == 0 else 1
    import mujoco.viewer

    keys = deque()
    translations = {
        ord("W"): (.02, 0, 0), ord("S"): (-.02, 0, 0),
        ord("A"): (0, .02, 0), ord("D"): (0, -.02, 0),
        ord("Q"): (0, 0, .02), ord("E"): (0, 0, -.02),
    }
    angle = np.deg2rad(3)
    rotations = {265: (0, angle, 0), 264: (0, -angle, 0),
                 263: (angle, 0, 0), 262: (-angle, 0, 0),
                 ord("Z"): (0, 0, angle), ord("X"): (0, 0, -angle)}
    paused = False
    with mujoco.viewer.launch_passive(scene.model, scene.data, key_callback=keys.append) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0, 0, args.rim_height - .1)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.3, 135, -40
        while viewer.is_running():
            start = time.monotonic()
            with viewer.lock():
                while keys:
                    key = keys.popleft()
                    if key in (ord("1"), ord("2"), ord("3")):
                        scene.selected = key - ord("1")
                    elif key in translations:
                        scene.move(translation=translations[key])
                    elif key in rotations:
                        scene.move(rotation=rotations[key])
                    elif key == ord("H"):
                        scene.hold(not scene.held())
                    elif key == ord("R"):
                        scene.reset()
                    elif key == ord(" "):
                        paused = not paused
                if not paused:
                    for _ in range(10):
                        scene.step()
                user = viewer.user_scn
                user.ngeom = 1
                mujoco.mjv_initGeom(user.geoms[0], mujoco.mjtGeom.mjGEOM_LABEL,
                                   np.zeros(3), np.array((0, 0, args.rim_height + .55)),
                                   np.eye(3).ravel(), np.ones(4))
                mode = "HELD" if scene.held() else "FREE"
                user.geoms[0].label = f"{scene.names[scene.selected]} | {mode}" + (" | PAUSED" if paused else "")
            viewer.sync()
            time.sleep(max(0, .02 - (time.monotonic() - start)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

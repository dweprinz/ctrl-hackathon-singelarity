"""Replay the team's static overhang and bottle tests with the tray scene's slab."""

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .flexible_slab import SEGMENTS, add_flexible_slab
from .panel_scene import ASSETS


def bench(dims, overhang, slab_model="coupled-strips"):
    root = ET.Element("mujoco", model="slab_test")
    ET.SubElement(root, "option", timestep=".002", integrator="implicitfast")
    ET.SubElement(ET.SubElement(root, "asset"), "material", name="insulation", rgba=".6 .46 .31 1")
    world = ET.SubElement(root, "worldbody")
    length = dims["inner_length"] - .004
    edge = length / 2 - overhang
    ET.SubElement(world, "geom", type="box", size="1 .5 .05", pos=f"{edge-1} 0 -.05")
    slab = ET.SubElement(world, "body", name="slab", pos=f"0 0 {dims['cavity_depth']/2}")
    ET.SubElement(slab, "freejoint")
    ET.SubElement(root, "compiler", angle="radian")
    add_flexible_slab(slab, dims, slab_model=slab_model, tendons=ET.SubElement(root, "tendon"))
    tip = slab.find(f".//body[@name='section_{SEGMENTS-1}']")
    ET.SubElement(tip, "site", name="tip", pos=f"{length/(2*SEGMENTS)} 0 {-dims['cavity_depth']/2}")
    if not overhang:
        # A vertically guided load stays centered on one pad. Footprint is assumed.
        bottle = ET.SubElement(world, "body", name="load", pos=f"0 0 {dims['cavity_depth']+.05}")
        ET.SubElement(bottle, "joint", type="slide", axis="0 0 1")
        ET.SubElement(bottle, "geom", type="box", size=".025 .025 .05",
                      mass=str(dims["slab_bottle_test"]["water_mass_kg"]))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def free_rebound(dims, slab_model):
    """Release an initially curved half-slab with its centre fixed in zero gravity."""
    xml = ET.Element("mujoco", model="bend_release")
    ET.SubElement(xml, "option", timestep=".002", gravity="0 0 0", integrator="implicitfast")
    ET.SubElement(ET.SubElement(xml, "asset"), "material", name="insulation")
    slab = ET.SubElement(ET.SubElement(xml, "worldbody"), "body", name="slab")
    ET.SubElement(xml, "compiler", angle="radian")
    add_flexible_slab(slab, dims, slab_model=slab_model, tendons=ET.SubElement(xml, "tendon"))
    tip = slab.find(f".//body[@name='section_{SEGMENTS-1}']")
    half_segment = (dims["inner_length"] - .004) / (2 * SEGMENTS)
    ET.SubElement(tip, "site", name="tip", pos=f"{half_segment} 0 0")
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    for i in range(SEGMENTS // 2 + 1, SEGMENTS):
        for lane in ([1] if slab_model in ("biaxial", "biaxial-firm") else range(3)):
            data.qpos[model.joint(f"bend_{i}_{lane}").qposadr[0]] = .07
    mujoco.mj_forward(model, data)
    initial = data.site("tip").xpos[2]
    peak = 0.
    for _ in range(round(1 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        peak = max(peak, data.site("tip").xpos[2])
    print(f"Free rebound: initial drop {-initial*1000:.1f} mm | peak past flat {peak*1000:.1f} mm")
    return np.isfinite(data.qpos).all() and not data.warning.number.any()


def run(slab_model="coupled-strips"):
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    valid = True
    for sample in dims["slab_bending_samples"] + [None]:
        overhang = sample["overhang_m"] if sample else 0
        model = bench(dims, overhang, slab_model)
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data, nstep=2500)
        mujoco.mj_forward(model, data)
        if sample:
            prediction = -data.site("tip").xpos[2]
            measured = sample["tip_drop_m"]
            tolerance = .02
            label = f"{100*overhang:.0f} cm overhang"
        else:
            target = next(s for s in dims["slab_bottle_test"]["samples"] if s["location"] == "center")
            measured = target["reported_indentation_m"]
            prediction = dims["cavity_depth"] - (data.body("load").xpos[2] - .05)
            tolerance = .005
            label = "Center bottle"
        print(f"{label}: simulated {100*prediction:.2f} cm, measured {100*measured:.1f} cm")
        valid &= np.isfinite(data.qpos).all() and not data.warning.number.any() and abs(prediction - measured) < tolerance
    return 0 if free_rebound(dims, slab_model) and valid else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slab-model", choices=("coupled-strips", "biaxial", "biaxial-firm"), default="biaxial-firm")
    raise SystemExit(run(parser.parse_args().slab_model))

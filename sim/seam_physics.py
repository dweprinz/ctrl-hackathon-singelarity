"""Measure passive edge shape and drag in the halfway-over, two-batt fixture."""

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .flexible_slab import SEGMENTS
from .panel_scene import ASSETS, SLAB_TRAY_FRICTION, scene_xml, vec
from .seam_pull import BATT_FRICTION, RIM, SeamPull, add_installed_slab, build, model_directory


def probe(directory, slab_model, wood, batt):
    m = build(directory, slab_model=slab_model, wood_friction=wood, batt_friction=batt)
    f = SeamPull(m, "wait")
    d = f.data
    # Probe the top of the robot-facing long edge at the two ends and the midpoint.
    edge = [m.geom(f"pad_surface_{i}_2_1").id for i in (0, SEGMENTS // 2, SEGMENTS - 1)]
    offsets = m.geom_size[edge] * [0, 1, 1]
    # Reference a flat batt with its lower face exactly at rim height.
    reference = (d.geom_xpos[edge, 2] + offsets[:, 2]) - (
        d.geom("base_6").xpos[2] - m.geom("base_6").size[2] - RIM
    )
    mujoco.mj_step(m, d, nstep=2500)
    mujoco.mj_forward(m, d)
    if not f.supported_across_seam() or any(f.touching()) or d.warning.number.any():
        raise RuntimeError("Invalid passive start")
    rotation = d.geom_xmat[edge].reshape(-1, 3, 3)
    top = d.geom_xpos[edge, 2] + (rotation[:, 2] * offsets).sum(axis=1)
    sag = (reference - top) * 1000

    force = drag_until_sliding(m, d)
    if any(f.touching()):
        raise RuntimeError("Robot touched slab during drag")
    return sag, force


def drag_until_sliding(m, d):
    loose = m.body("slab").id
    # Distribute horizontal force by mass to avoid a spurious pull-point torque.
    bodies = np.flatnonzero(m.body_rootid == loose)
    share = m.body_mass[bodies] / m.body_mass[bodies].sum()
    y0 = d.subtree_com[loose, 1]
    elapsed = 0.0
    while elapsed < 20:
        elapsed += 10 * m.opt.timestep
        newtons = 2 * elapsed
        d.xfrc_applied[bodies, 1] = share * newtons
        mujoco.mj_step(m, d, nstep=10)
        mujoco.mj_forward(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError("Invalid drag trial")
        if d.subtree_com[loose, 1] - y0 >= 0.005:
            return newtons
    return None


def flat_drag(surface):
    """Slide across one isolated material on a rimless test fixture."""
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    xml = scene_xml(RIM, adjacent=True, slab_model="biaxial")
    world = xml.find("worldbody")
    for panel in world.findall("body"):
        for geom in panel.findall("geom[@type='box']"):
            if "rail" in geom.get("name", ""):
                panel.remove(geom)
    pairs = xml.find("contact")
    for pair in list(pairs):
        if "rail" in pair.get("geom1"):
            pairs.remove(pair)
    z = RIM - dims["cavity_depth"] / 2 + .002
    if surface == "batt":
        add_installed_slab(xml, dims["backing_thickness"] / 2, BATT_FRICTION)
        z += dims["cavity_depth"]
    world.find("body[@name='slab']").set("pos", vec((0, -dims["outer_width"] / 2, z)))
    m = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, nstep=2500)
    mujoco.mj_forward(m, d)
    loose = m.body("slab").id
    supports = {m.geom(g).name for c in d.contact if c.dist <= 0
                and loose in m.body_rootid[m.geom_bodyid[c.geom]]
                for g in c.geom if m.body_rootid[m.geom_bodyid[g]] != loose}
    expected = "installed_pad_surface_" if surface == "batt" else "panel_1_backing"
    if not supports or not all(name.startswith(expected) for name in supports):
        raise RuntimeError(f"Unexpected contact on {surface}: {supports}")
    return drag_until_sliding(m, d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    directory = model_directory(args.model_dir)
    cases = [
        ("coupled-strips", SLAB_TRAY_FRICTION, BATT_FRICTION),
        ("biaxial", SLAB_TRAY_FRICTION, BATT_FRICTION),
        ("biaxial-firm", SLAB_TRAY_FRICTION, BATT_FRICTION),
        ("biaxial-firm", SLAB_TRAY_FRICTION / 2, BATT_FRICTION),
        ("biaxial-firm", SLAB_TRAY_FRICTION, BATT_FRICTION / 2),
    ]
    for model, wood, batt in cases:
        sag, force = probe(directory, model, wood, batt)
        result = "over 40 N" if force is None else f"{force:.1f} N"
        print(f"{model}, wood {wood:.2f}, batt {batt:.2f} | "
              f"edge drop (end, middle, end) {sag.round(1)} mm | "
              f"force at 5 mm travel {result}", flush=True)
    for surface in ("OSB", "batt"):
        force = flat_drag(surface)
        result = "over 40 N" if force is None else f"{force:.1f} N"
        print(f"Flat {surface} only | force at 5 mm travel {result}", flush=True)

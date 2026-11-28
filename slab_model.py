"""The insulation slab with bending across its width as well as along it.

Derck's model (sim/flexible_slab.py) is a chain of 13 sections hinged along the slab; each
section is rigid across its 51.75 cm width. On the rig a slab that spans the cavity sags in the
middle and its belly catches on the rail's inner edge (the tilt test, 2026-11-28), and once part
of it has sagged in it cannot be slid back out. The rigid sections cannot sag that way: an
unsupported long edge tips the whole section instead.

Here each section is split into PADS_ACROSS strips across the width. The middle strip is the
section body and keeps its name (section_<i>), so the lengthwise chain, its hinges and every name
slab_env.py looks up stay as they were. The two side strips are children named
section_<i>_side<col>, joined to the middle strip by a hinge along the slab (axis x) at the strip
boundary. Each strip carries the compressible pad above it (pad_<i>_<col>, unchanged).

Widthwise stiffness: the lengthwise BENDING_RIGIDITY (effective EI of the whole width, from the
overhang tests) per metre of width, times the section length, over the strip width, as a hinge
stiffness, scaled by WIDTH_FACTOR. Three strips are a coarse beam, so the factor is set so that a
25 cm overhang droops the same across the slab as along it (equal stiffness both ways). Replace
that with the rig's widthwise sag measurement when there is one.

    import slab_model; slab_model.install()      # before slab_env.build_model / panel_scene.scene_xml
    python slab_model.py check                   # overhang and spanning tests against the rigid-across model
"""

import sys
import xml.etree.ElementTree as ET

import numpy as np

SEGMENTS, PADS_ACROSS = 13, 3
BENDING_RIGIDITY = 1.15      # N m^2 for the whole width, as sim/flexible_slab.py (overhang tests)
WIDTH_FACTOR = 0.3           # hinge stiffness over the naive estimate: with 3 strips, 0.3 makes a 25 cm overhang
                             # droop the same across as along (2.7 / 2.5 cm), i.e. wool equally stiff both ways
WIDTH_RANGE = 25             # degrees each side strip may fold relative to the middle one (written in
                             # radians: sim.panel_scene compiles with angle="radian")


def values(array):
    return " ".join(map(str, np.ravel(array)))


def add_flexible_slab(body, dims, deformable=None, *, tendons=None, slab_model=None):
    """Same interface as sim.flexible_slab.add_flexible_slab. The caller owns the free joint.
    tendons and slab_model are accepted for sim.panel_scene's call and ignored: this is one model,
    with no tendons."""
    length = (dims["inner_length"] - .004) / SEGMENTS
    width = (dims["inner_width"] - .004) / PADS_ACROSS
    depth = dims["cavity_depth"]
    mass = np.mean(dims["slab_mass_samples_kg"]) / SEGMENTS
    bottle = dims["slab_bottle_test"]
    drop = next(s["reported_indentation_m"] for s in bottle["samples"] if s["location"] == "center")
    pad_stiffness = bottle["water_mass_kg"] * 9.81 / drop
    center = SEGMENTS // 2
    per_width = BENDING_RIGIDITY / (dims["inner_width"] - .004)          # N m^2 per metre of width
    across_stiffness = WIDTH_FACTOR * per_width * length / width          # N m / rad, hinge between strips

    skin = None
    if deformable is not None:
        from tools.build_panel_assets import slab_mesh

        vertices, uv, faces = slab_mesh()
        top_faces = faces[(vertices[faces, 2] > 0).all(axis=1)]
        bottom_faces = top_faces[:, ::-1] + len(vertices)
        faces = np.vstack((faces[(vertices[faces, 2] > 0).any(axis=1)], bottom_faces))
        top_count = int(top_faces.max()) + 1
        bottom = vertices[:top_count].copy()
        bottom[:, 2] = -depth / 2
        vertices = np.vstack((vertices, bottom))
        uv = np.vstack((uv, uv[:top_count]))
        skin = ET.SubElement(deformable, "skin", name="slab_surface", material="insulation",
                             vertex=values(vertices), texcoord=values(uv), face=values(faces))
        along = np.clip(vertices[:, 0] / length + center, 0, SEGMENTS - 1)
        across = np.clip(vertices[:, 1] / width + 1, 0, PADS_ACROSS - 1)
        top = vertices[:, 2] > 0

    def bind(name, x, y, weights):
        ids = np.flatnonzero(weights > 0)
        if len(ids):
            ET.SubElement(skin, "bone", body=name, bindpos=f"{x} {y} 0", bindquat="1 0 0 0",
                          vertid=values(ids), vertweight=values(weights[ids]))

    contact = dict(type="box", material="insulation", contype="2", conaffinity="1", friction=".8 .01 .001",
                   solref=".01 1")
    if skin is not None:
        contact.update(rgba="0 0 0 0", group="3")

    def strip(holder, index, col, y):
        """Base block and pad of one strip, in `holder`'s frame with the strip centred at y."""
        ET.SubElement(holder, "geom", name=f"base_{index}" if col == 1 else f"base_{index}_{col}",
                      size=f"{length / 2} {width / 2} {depth * .30}", pos=f"0 {y} {-depth * .20}",
                      mass=str(mass * .85 / PADS_ACROSS), **contact)
        pad = ET.SubElement(holder, "body", name=f"pad_{index}_{col}", pos=f"0 {y} 0")
        ET.SubElement(pad, "joint", type="slide", axis="0 0 1", range=f"{-depth * .34} 0",
                      stiffness=str(pad_stiffness), damping="2")
        ET.SubElement(pad, "geom", name=f"pad_surface_{index}_{col}", size=f"{length / 2} {width / 2} {depth * .21}",
                      pos=f"0 0 {depth * .29}", mass=str(mass * .15 / PADS_ACROSS), **contact)
        return pad

    def section(parent, index, direction=0):
        if direction:
            parent = ET.SubElement(parent, "body", name=f"section_{index}", pos=f"{direction * length} 0 0")
            ET.SubElement(parent, "joint", type="hinge", axis="0 1 0", pos=f"{-direction * length / 2} 0 0",
                          stiffness=str(BENDING_RIGIDITY / length), damping=".08", limited="true", range=f"{-np.radians(55)} {np.radians(55)}")
        x = (index - center) * length
        wx = np.maximum(0, 1 - np.abs(along - index)) if skin is not None else None
        for col in range(PADS_ACROSS):
            offset = (col - 1) * width
            if col == 1:
                holder, y = parent, 0.0
            else:                                     # a side strip, hinged to the middle one along x
                side = 1 if col > 1 else -1
                holder = ET.SubElement(parent, "body", name=f"section_{index}_side{col}", pos=f"0 {offset} 0")
                ET.SubElement(holder, "joint", type="hinge", axis="1 0 0", pos=f"0 {-side * width / 2} {-depth * .20}",
                              stiffness=str(across_stiffness), damping=".08", limited="true",
                              range=f"{-np.radians(WIDTH_RANGE)} {np.radians(WIDTH_RANGE)}")
                y = 0.0
            pad = strip(holder, index, col, y)
            if skin is not None:
                wy = np.maximum(0, 1 - np.abs(across - col))
                bind(holder.get("name"), x, offset, wx * wy * ~top)
                bind(pad.get("name"), x, offset, wx * wy * top)
        return parent

    section(body, center)
    for direction in (-1, 1):
        parent = body
        for offset in range(1, center + 1):
            parent = section(parent, center + direction * offset, direction)


# Calibrated 2026-11-28 against the rig and the human recordings (runs/tests/slab_calib.py, plastic.py,
# replay_booth18.py): a square slab put on the rails stays up and does not sink into the cavity; a slab too
# close, pushed square from the near face, sits wedged at about the recorded angle (booth_18: 0.5 cm mean gap
# in cross-section) and a press on top (35 N per hand at +-25 cm) seats it; across it stays a straight plate,
# as recorded. All at timber friction 1.3, which also gives the rig's 54 deg tilt test. The wall grip that
# keeps it from sinking comes from the oversize pressing the edges on the walls, not from higher friction.
# The earlier values (width factor 0.7, squeeze 60 N/m, slab 4 mm narrower) let the slab drop in by itself.
# The probe's dent (0.6 cm at 6 N) is matched without change (runs/tests/dent.py).
MIX_WIDTH_FACTOR = 2.0       # crosswise hinge stiffness, times Derck's biaxial value (with his 0.3 calibration)
MIX_LENGTH_FACTOR = 0.8      # lengthwise hinge stiffness, times Derck's biaxial value (overhang tests: 7.0 cm at 40 cm)
MIX_OVERSIZE = 0.010         # the slab is this much wider than the cavity, as a batt cut to fit is

SQUEEZE_STIFFNESS = 250.0    # N/m per outer lane of each section: ~32 N to squeeze a whole edge 1 cm
SQUEEZE_RANGE = 0.015        # metres each long edge may give inwards


def add_mixed_slab(body, dims, deformable=None, *, tendons=None, slab_model=None, width_factor=None, length_factor=None,
                   squeeze=None, oversize=None):
    """Derck's "biaxial" slab (sim/flexible_slab.py) with softer crosswise hinges.

    His model ties neighbouring sections' crosswise folds together with tendons and damps every
    hinge, so a sagging edge stays smooth and settles; but its crosswise hinges are about three
    times stiffer than the overhang tests suggest for wool that is equally stiff both ways, so a
    slab spanning the cavity hardly sags. Here those hinges (and their damping) are scaled by
    `width_factor` (MIX_WIDTH_FACTOR); everything else is his. Needs the scene's <tendon> element.

    The slab can also give across its width: each outer lane slides inwards against a spring
    (`squeeze` N/m per lane and section, SQUEEZE_STIFFNESS; 0 turns it off), up to SQUEEZE_RANGE.
    Without it a slab cannot enter a cavity of its own width: tilted with its far edge in, its
    52.6 cm cross-section diagonal is wider than the 51.75 cm opening and it jams between the
    far wall and the near rail, where real wool squashes at the corners and goes in.
    """
    from sim.flexible_slab import add_flexible_slab as derck
    if tendons is None:
        raise ValueError("the mixed slab needs a <tendon> element (sim.panel_scene passes one)")
    across = MIX_WIDTH_FACTOR if width_factor is None else width_factor
    along = MIX_LENGTH_FACTOR if length_factor is None else length_factor
    dims = dict(dims)               # Derck's builder makes the slab 4 mm narrower than inner_width
    dims["inner_width"] += 0.004 + (MIX_OVERSIZE if oversize is None else oversize)
    derck(body, dims, deformable, tendons=tendons, slab_model="biaxial")
    for joint in body.iter("joint"):
        name = joint.get("name") or ""
        factor = across if name.startswith("cross_") else along if name.startswith("bend_") else None
        if factor is not None:
            for key in ("stiffness", "damping"):
                joint.set(key, str(float(joint.get(key)) * factor))
    k = SQUEEZE_STIFFNESS if squeeze is None else squeeze
    if k > 0:
        for lane_body in list(body.iter("body")):
            name = lane_body.get("name") or ""
            if name.startswith("section_") and name.endswith(("_0", "_2")) and name.count("_") == 2:
                inward = 1.0 if name.endswith("_0") else -1.0           # lane 0 lies at -y, lane 2 at +y
                low, high = (0.0, SQUEEZE_RANGE) if inward > 0 else (-SQUEEZE_RANGE, 0.0)
                ET.SubElement(lane_body, "joint", name=f"squeeze_{name[len('section_'):]}", type="slide", axis="0 1 0",
                              limited="true", range=f"{low} {high}", stiffness=str(k), damping=str(0.05 * k),
                              armature="0.01")


def install():
    """Make panel_scene build this slab instead of the rigid-across one."""
    try:
        from sim import panel_scene
    except ImportError:
        import panel_scene
    panel_scene.add_flexible_slab = add_flexible_slab
    return panel_scene


# ---- checks
def _scene(model_fn, support, extra=""):
    """A slab of the given model on a support made of boxes; returns (model, data)."""
    import mujoco
    try:
        from sim import panel_scene
    except ImportError:
        import panel_scene
    dims = panel_scene.DIMS if hasattr(panel_scene, "DIMS") else __import__("json").loads(
        (panel_scene.ASSETS / "dimensions.json").read_text())
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")              # as sim.panel_scene
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast", cone="elliptic", impratio="10")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", name="insulation")
    world = ET.SubElement(root, "worldbody")
    for name, centre, half in support:
        ET.SubElement(world, "geom", name=name, type="box", pos=values(centre), size=values(half), friction="1.0 .01 .001")
    slab = ET.SubElement(world, "body", name="slab", pos=extra or "0 0 0.2")
    ET.SubElement(slab, "freejoint")
    model_fn(slab, dims)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, mujoco.MjData(model), dims


def _settle(model, data, seconds=4.0):
    import mujoco
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def _lowest(model, data, prefix=("base_",)):
    """Lowest z of each base geom's bottom face centre, keyed by name."""
    import mujoco
    out = {}
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith(prefix):
            half = model.geom_size[g]
            corners = np.array([[sx * half[0], sy * half[1], -half[2]] for sx in (-1, 1) for sy in (-1, 1)])
            world = data.geom_xpos[g] + corners @ data.geom_xmat[g].reshape(3, 3).T
            out[name] = world[:, 2].min()
    return out


def check():
    from sim.flexible_slab import add_flexible_slab as rigid_across
    models = {"Derck (rigid across)": rigid_across, "this (bends across)": add_flexible_slab}
    depth = 0.116
    top = 0.5
    print("Widthwise overhang: slab lying along x on a table edge at y = 0, overhanging 25 cm across")
    for label, fn in models.items():
        width = 0.5135
        over = 0.25
        table = [("table", (0, -1.0, top - 0.05), (1.0, 1.0, 0.05))]
        model, data, dims = _scene(fn, table, extra=f"0 {over - width / 2} {top + depth / 2 + 0.002}")
        _settle(model, data)
        low = _lowest(model, data)
        free = [z for n, z in low.items() if n.endswith("_2")] or [min(low.values())]
        print(f"  {label:22s} free long edge drops {100 * (top - float(np.mean(free))):5.1f} cm below the table top")
    print("Spanning: slab lying along x across a 49 cm gap, each long edge on about 1.2 cm of support")
    for label, fn in models.items():
        gap = 0.49
        rails = [("near", (0, -gap / 2 - 0.05, top - 0.05), (1.0, 0.05, 0.05)),
                 ("far", (0, gap / 2 + 0.05, top - 0.05), (1.0, 0.05, 0.05))]
        model, data, dims = _scene(fn, rails, extra=f"0 0 {top + depth / 2 + 0.002}")
        _settle(model, data)
        low = _lowest(model, data)
        print(f"  {label:22s} lowest point {100 * (top - min(low.values())):5.1f} cm below the rail tops "
              f"(slab centre z {data.qpos[2]:.3f})")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    else:
        print(__doc__)

"""Insulation with coupled lengthwise strips and independently compressible surface cells."""

import xml.etree.ElementTree as ET

import numpy as np


SEGMENTS = 13
PADS_ACROSS = 3
BENDING_RIGIDITY = 1.15  # Effective EI in N m², calibrated against the overhang tests.
BEND_DAMPING = 2.25  # Original full-width model, N m s/rad per hinge.
STRIP_DAMPING = 2.1  # Provisional, per strip hinge.
PAD_RELAXATION = .35  # Seconds, provisional ratio of damping to stiffness.
PAD_ARMATURE = .04  # Additional slider inertia for stable contacts at a 2 ms time step.


def values(array):
    return " ".join(map(str, array.ravel()))


def add_flexible_slab(body, dims, deformable=None, *, tendons=None, slab_model="coupled-strips"):
    """The caller owns the central body's free joint and world pose."""
    length = (dims["inner_length"] - .004) / SEGMENTS
    width = (dims["inner_width"] - .004) / PADS_ACROSS
    depth = dims["cavity_depth"]
    mass = np.mean(dims["slab_mass_samples_kg"]) / SEGMENTS
    bottle = dims["slab_bottle_test"]
    drop = next(s["reported_indentation_m"] for s in bottle["samples"] if s["location"] == "center")
    pad_stiffness = bottle["water_mass_kg"] * 9.81 / drop
    center = SEGMENTS // 2

    skin = None
    if deformable is not None:
        from tools.build_panel_assets import slab_mesh

        vertices, uv, faces = slab_mesh()
        # The rigid mesh has a triangle fan underneath. A gridded underside can bend.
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
        ET.SubElement(skin, "bone", body=name, bindpos=f"{x} {y} 0", bindquat="1 0 0 0",
                      vertid=values(ids), vertweight=values(weights[ids]))

    if slab_model not in ("coupled-strips", "biaxial", "biaxial-firm", "legacy"):
        raise ValueError(f"Unknown slab model {slab_model}")
    biaxial = slab_model in ("biaxial", "biaxial-firm")
    firm = slab_model == "biaxial-firm"
    split = slab_model != "legacy"
    if split and tendons is None:
        raise ValueError("Adjacent bending strips require a tendon section")
    # High-load stops from the Terra firm profile keep small-load calibration intact
    # while preventing unrealistic folds (>7 deg/hinge) or deep hand dimples (>22 mm).
    bend_limit = np.deg2rad(7.0)
    bend_range = f"{-bend_limit} {bend_limit}" if firm else ("-.96 .96" if split else "-55 55")
    pad_travel = 0.022 if firm else depth * .34
    stop = {"solreflimit": ".005 1", "solimplimit": ".95 .99 .001"} if firm else {}

    n_pads = PADS_ACROSS * (3 if split else 1)

    def section(parent, index, direction=0, lane=1):
        tag = str(index) if lane == 1 else f"{index}_{lane}"
        y = (lane - 1) * width
        if direction:
            parent = ET.SubElement(parent, "body", name=f"section_{tag}", pos=f"{direction * length} 0 0")
            chains = 3 if slab_model == "coupled-strips" else 1
            stiffness = BENDING_RIGIDITY / (length * chains)
            damping = 3 * STRIP_DAMPING / chains if split else BEND_DAMPING
            ET.SubElement(parent, "joint", name=f"bend_{index}_{lane}", type="hinge", axis="0 1 0",
                          pos=f"{-direction * length / 2} 0 0", stiffness=str(stiffness),
                          damping=str(damping), limited="true", range=bend_range, **stop)
        elif y:
            parent = ET.SubElement(parent, "body", name=f"section_{tag}", pos=f"0 {y} 0")
            if biaxial:
                # Widthwise EI for this slice: 0.3x coarse-3-strip calibration factor
                # (matches isotropic droop on 25 cm overhang across vs along).
                k = 0.3 * BENDING_RIGIDITY * length / (PADS_ACROSS * width**2)
                ET.SubElement(parent, "joint", name=f"cross_{tag}", type="hinge",
                              axis="1 0 0", pos=f"0 {-y/2} 0", limited="true", range=bend_range,
                              stiffness=str(k), damping=str(k * .12), **stop)
        # Slab elements contact the tray and external objects, including a test load.
        contact = dict(type="box", material="insulation", contype="2", conaffinity="1",
                       friction=".8 .01 .001", solref=".01 1")
        if skin is not None:
            contact.update(rgba="0 0 0 0", group="3")
            x = (index - center) * length
            wx = np.maximum(0, 1 - np.abs(along - index))
            wy = np.maximum(0, 1 - np.abs(across - lane)) if split else 1
            bind(parent.get("name"), x, y, wx * wy * ~top)
        share = 1 / 3 if split else 1
        ET.SubElement(parent, "geom", name=f"base_{tag}", size=f"{length/2} {width*PADS_ACROSS*share/2} {depth*.30}",
                      pos=f"0 0 {-depth*.20}", mass=str(mass * .85 * share), **contact)
        for col in ([lane] if split else range(PADS_ACROSS)):
            count = 3 if split else 1
            pad_width = width / count
            for sub in range(-(count // 2), count // 2 + 1):
                pad_y = (col - 1) * width + sub * pad_width
                tag = f"{index}_{col}" + (f"_{sub}" if sub else "")
                pad = ET.SubElement(parent, "body", name=f"pad_{tag}", pos=f"0 {pad_y-y} 0")
                if skin is not None:
                    # The top skin follows local surface cells independently of
                    # the wider strips underneath. Clamp beyond the end cell.
                    n = PADS_ACROSS * count
                    u = np.clip(vertices[:, 1] / pad_width + (n - 1) / 2, 0, n - 1)
                    wy = np.maximum(0, 1 - np.abs(u - (col * count + count // 2 + sub)))
                    bind(pad.get("name"), x, pad_y, wx * wy * top)
                damping = pad_stiffness * PAD_RELAXATION if split else 2.
                ET.SubElement(pad, "joint", type="slide", axis="0 0 1", limited="true", range=f"{-pad_travel} 0",
                              stiffness=str(pad_stiffness), damping=str(damping),
                              armature=str(PAD_ARMATURE if split else 0.), **stop)
                ET.SubElement(pad, "geom", name=f"pad_surface_{tag}", size=f"{length/2} {pad_width/2} {depth*.21}",
                              pos=f"0 0 {depth*.29}", mass=str(mass * .15 / n_pads), **contact)
        if biaxial and lane == 1:
            for outer_lane in (0, 2):
                section(parent, index, lane=outer_lane)
        return parent

    for lane in (range(3) if split and not biaxial else [1]):
        anchor = section(body, center, lane=lane)
        for direction in (-1, 1):
            parent = anchor
            for offset in range(1, center + 1):
                parent = section(parent, center + direction * offset, direction, lane)

    if biaxial:
        # Penalize abrupt changes of cross-slope between adjacent slices.
        for i in range(1, SEGMENTS):
            for lane in (0, 2):
                spring = ET.SubElement(tendons, "fixed", stiffness="5", damping=".35", springlength="0")
                for row, coef in ((i, 1), (i - 1, -1)):
                    ET.SubElement(spring, "joint", joint=f"cross_{row}_{lane}", coef=str(coef))
    elif split:
        # Adjacent lanes resist differences in curvature. Uniform bending of
        # all three leaves these differential springs unloaded.
        for i in range(SEGMENTS):
            if i != center:
                for lane in (0, 1):
                    spring = ET.SubElement(tendons, "fixed", stiffness="5", damping="0.35", springlength="0")
                    for col, coef in ((lane, 1), (lane + 1, -1)):
                        ET.SubElement(spring, "joint", joint=f"bend_{i}_{col}", coef=str(coef))

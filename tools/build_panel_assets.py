"""Build measured tray geometry with surface textures sampled from reference photos."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


LENGTH, WIDTH, DEPTH = 1.31, 0.6175, 0.128
INNER_LENGTH, INNER_WIDTH, CAVITY_DEPTH = 1.21, 0.5175, 0.116
BASE = round(DEPTH - CAVITY_DEPTH, 6)
RIM = round((LENGTH - INNER_LENGTH) / 2, 6)


def box(center, size):
    center, half = np.array(center), np.array(size) / 2
    faces = [
        ((-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1)),
        ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)),
        ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)),
        ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)),
        ((1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)),
        ((-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)),
    ]
    vertices, uv, triangles = [], [], []
    for face in faces:
        offset = len(vertices)
        vertices.extend(center + np.array(face) * half)
        uv.extend(((0, 0), (1, 0), (1, 1), (0, 1)))
        triangles.extend(((offset, offset + 1, offset + 2), (offset, offset + 2, offset + 3)))
    return np.array(vertices), np.array(uv), np.array(triangles)


def write_obj(path, parts, materials):
    lines = ["# Metres; measured reference geometry, not a photogrammetric reconstruction.",
             f"mtllib {path.stem}.mtl"]
    offset = 1
    for name, material, (vertices, uv, faces) in parts:
        lines.extend((f"# {name}", f"usemtl {material}"))
        lines.extend("v " + " ".join(f"{n:.7f}" for n in row) for row in vertices)
        lines.extend("vt " + " ".join(f"{n:.7f}" for n in row) for row in uv)
        lines.extend("f " + " ".join(f"{i + offset}/{i + offset}" for i in face) for face in faces)
        offset += len(vertices)
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".mtl").write_text("\n".join(
        f"newmtl {name}\nKd 1 1 1\nmap_Kd {texture}\n" for name, texture in materials.items()
    ))


def slab_mesh():
    nx, ny = 81, 37
    xs = np.linspace(-INNER_LENGTH / 2, INNER_LENGTH / 2, nx)
    ys = np.linspace(-INNER_WIDTH / 2, INNER_WIDTH / 2, ny)
    vertices, uv, faces = [], [], []
    # Small deterministic undulations provide surface detail.
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            ripple = .0014 * np.sin(55*x + 17*y) * np.sin(29*y - 8*x)
            vertices.append((x, y, CAVITY_DEPTH / 2 + ripple))
            uv.append((i / (nx - 1), j / (ny - 1)))
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.extend(((a, a + 1, a + nx + 1), (a, a + nx + 1, a + nx)))
    perimeter = (list(range(nx)) + [j * nx + nx - 1 for j in range(1, ny)]
                 + list(range(ny * nx - 2, (ny - 1) * nx - 1, -1))
                 + [j * nx for j in range(ny - 2, 0, -1)])
    side_offset = len(vertices)
    for k, index in enumerate(perimeter):
        x, y, z = vertices[index]
        vertices.extend(((x, y, z), (x, y, -CAVITY_DEPTH / 2)))
        uv.extend(((k / len(perimeter) * 4, 1), (k / len(perimeter) * 4, 0)))
    for k in range(len(perimeter)):
        a = side_offset + 2 * k
        b = side_offset + 2 * ((k + 1) % len(perimeter))
        faces.extend(((a, a + 1, b + 1), (a, b + 1, b)))
    bottom = len(vertices)
    vertices.extend(((0, 0, -CAVITY_DEPTH / 2),))
    uv.extend(((.5, .5),))
    for k in range(len(perimeter)):
        a = side_offset + 2 * k + 1
        b = side_offset + 2 * ((k + 1) % len(perimeter)) + 1
        faces.append((bottom, b, a))
    return np.array(vertices), np.array(uv), np.array(faces)


def texture(photos, filename, quad, size, output):
    image = Image.open(photos / filename).convert("RGB")
    # Coordinates are specified on a 600px-wide reference view, in UL, LL, LR, UR order.
    factor = image.width / 600
    coords = tuple(value * factor for point in quad for value in point)
    image.transform(size, Image.Transform.QUAD, coords, Image.Resampling.BICUBIC).save(output)


def build(photos, output):
    output.mkdir(parents=True, exist_ok=True)
    texture(photos, "IMG_3457.jpg", ((80, 80), (82, 300), (385, 233), (213, 73)),
            (2048, 1024), output / "insulation.png")
    texture(photos, "IMG_3462.jpg", ((113, 175), (310, 352), (423, 248), (225, 155)),
            (2048, 1024), output / "osb.png")
    texture(photos, "IMG_3462.jpg", ((240, 130), (240, 146), (427, 235), (427, 219)),
            (2048, 256), output / "timber.png")
    components = [("backing", "osb", (0, 0, BASE / 2 - DEPTH / 2), (LENGTH, WIDTH, BASE))]
    for sign in (-1, 1):
        components.append((f"long_rail_{sign}", "timber", (0, sign * (WIDTH - RIM) / 2, BASE / 2),
                           (LENGTH, RIM, CAVITY_DEPTH)))
        components.append((f"end_rail_{sign}", "timber", (sign * (LENGTH - RIM) / 2, 0, BASE / 2),
                           (RIM, INNER_WIDTH, CAVITY_DEPTH)))
    write_obj(output / "tray.obj", [(n, m, box(c, s)) for n, m, c, s in components],
              {"osb": "osb.png", "timber": "timber.png"})
    # Separate OBJ files keep the two materials separate when loaded by MuJoCo.
    for material in ("osb", "timber"):
        write_obj(output / f"tray_{material}.obj",
                  [(n, m, box(c, s)) for n, m, c, s in components if m == material],
                  {material: f"{material}.png"})
    write_obj(output / "insulation.obj", [("insulation", "insulation", slab_mesh())],
              {"insulation": "insulation.png"})
    dimensions = {
        "units": "metres", "outer_length": LENGTH, "outer_width": WIDTH, "outer_depth": DEPTH,
        "inner_length": INNER_LENGTH, "inner_width": INNER_WIDTH, "cavity_depth": CAVITY_DEPTH,
        "rim_width": RIM, "backing_thickness": BASE,
        "measured_rim_height": .798,
        "height_note": "Measured starting rim height is 79.8 cm; panel position and tilt remain adjustable.",
        "geometry_method": "Measured rigid tray; photo-derived surface textures.",
        "insulation_note": "The team confirmed that the slab length, width and thickness match the cavity dimensions. Surface ripples are illustrative.",
        "slab_mass_samples_kg": [1.440, 1.515],
        # Interpret the team's distance pairs as unsupported length and tip drop.
        "slab_bending_samples": [
            {"overhang_m": .30, "tip_drop_m": .035},
            {"overhang_m": .40, "tip_drop_m": .070},
            {"overhang_m": .50, "tip_drop_m": .150},
        ],
        "slab_bottle_test": {
            "water_mass_kg": .500,
            "samples": [
                {"location": "near the edge", "reported_depth_below_rim_m": .020},
                {"location": "center", "reported_indentation_m": .020},
            ],
        },
        "components": [{"name": n, "material": m, "center": c, "size": s} for n, m, c, s in components],
        "texture_sources": ["IMG_3457.jpg", "IMG_3462.jpg"],
    }
    (output / "dimensions.json").write_text(json.dumps(dimensions, indent=2) + "\n")
    print(f"Wrote measured OBJ assets and photo textures to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "assets/panels")
    args = parser.parse_args()
    build(args.photos_dir, args.output)

"""Compare the surface displacement at a press and one cell-width beside it."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .panel_scene import scene_xml

FPS = 25
PRESS_START, RELEASE, END = 0.4, 2.4, 4.4


def trial(version, force, video):
    root = scene_xml(slab_model=version)
    slab = root.find(".//body[@name='slab']")
    # Both observations are at the same world locations in the level, seated slab.
    # In the original model both locations lie on one 171 mm-wide surface cell.
    loaded = slab.find(".//body[@name='pad_1_2']")
    beside = slab.find(".//body[@name='pad_1_2_-1']") if version != "legacy" else loaded
    width = float(loaded.find("geom").get("size").split()[1]) * 2
    separation = width if version != "legacy" else width / 3
    for i, (body, offset) in enumerate(
        ((loaded, 0.0), (beside, 0.0 if beside is not loaded else -separation))
    ):
        geom = body.find("geom")
        z = float(geom.get("pos").split()[2]) + float(geom.get("size").split()[2])
        ET.SubElement(
            body,
            "site",
            name=f"probe_{i}",
            pos=f"0 {offset} {z}",
            size=".005",
            rgba="1 .31 .1 1" if i == 0 else ".08 .55 1 1",
        )
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, nstep=1000)
    mujoco.mj_forward(m, d)
    probes = [m.site(f"probe_{i}").id for i in range(2)]
    initial = d.site_xpos[probes, 2].copy()
    body = m.body("pad_1_2").id
    camera = mujoco.MjvCamera()
    camera.lookat[:] = d.site_xpos[probes].mean(0)
    camera.distance, camera.azimuth, camera.elevation = 0.46, 55, -30
    renderer = mujoco.Renderer(m, height=320, width=440) if video else None
    depths, images = [], []
    try:
        for k in range(round(END * FPS) + 1):
            t = k / FPS
            depths.append((initial - d.site_xpos[probes, 2]) * 1000)
            if renderer:
                renderer.update_scene(d, camera=camera)
                images.append(renderer.render().copy())
            d.xfrc_applied[body, 2] = -force if PRESS_START <= t < RELEASE else 0.0
            mujoco.mj_step(m, d, nstep=round(1 / (FPS * m.opt.timestep)))
            mujoco.mj_forward(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError(f"Unstable {version} press")
    finally:
        if renderer:
            renderer.close()
    return np.array(depths), images


def compare(force, output):
    results = [
        trial(version, force, output is not None)
        for version in ("legacy", "coupled-strips")
    ]
    for label, (depth, _) in zip(("Original", "Revised"), results):
        at_release = round(RELEASE * FPS)
        after = depth[at_release:, 0]
        recovery = np.flatnonzero(after < 0.1 * after[0])
        print(
            f"{label}: under {force:g} N, pressed spot {depth[at_release, 0]:.1f} mm, "
            f"57 mm beside it {depth[at_release, 1]:.1f} mm; "
            f"dent at release +0.40 s {after[10]:.1f} mm; "
            f"90% recovery {recovery[0] / FPS if recovery.size else float('nan'):.2f} s"
        )
    if output is None:
        return
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (880, 408),
        fps=FPS,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    font = ImageFont.load_default(size=17)
    try:
        for k in range(len(results[0][0])):
            canvas = Image.new("RGB", (880, 408), "#19212a")
            draw = ImageDraw.Draw(canvas)
            t = k / FPS
            phase = (
                "Unloaded"
                if t < PRESS_START
                else (
                    f"{force:g} N press"
                    if t < RELEASE
                    else f"Released  {t - RELEASE:.2f} s"
                )
            )
            for side, (title, (depth, frames)) in enumerate(
                zip(("Original slab", "Revised slab"), results)
            ):
                x = 440 * side
                canvas.paste(Image.fromarray(frames[k]), (x, 39))
                draw.text((x + 12, 10), title, font=font)
                draw.text((x + 217, 10), phase, font=font)
                draw.text(
                    (x + 12, 372),
                    f"Pressed  {depth[k, 0]:.0f} mm",
                    fill="#ff9c74",
                    font=font,
                )
                draw.text(
                    (x + 187, 372),
                    f"57 mm beside  {depth[k, 1]:.0f} mm",
                    fill="#80bffa",
                    font=font,
                )
            writer.send(np.asarray(canvas).tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", type=float, default=12.0)
    p.add_argument("--video", type=Path)
    args = p.parse_args()
    if not np.isfinite(args.force) or args.force <= 0:
        p.error("Select a positive, finite downward force.")
    compare(args.force, args.video)

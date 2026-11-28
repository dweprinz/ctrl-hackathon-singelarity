"""booth_18 in rerun: the recorded depth (grey points, tray coordinates) with the simulated slab's top surface
(orange) over it, the colour video, and recorded vs simulated band heights over time.

Recorded side: ~/gm461_recordings/_depth/<take>/{clouds,heights}.npz and tray.json from tools/rec_depth.py,
colour frames from ~/gm461_recordings/_frames/<take>/. All local (the recordings are confidential); the .rrd
is written next to them. The sim repeats the take with the calibrated slab (timber 1.3, 10 mm oversize):
settled 15 cm too close (shown from frame 24), two-hand push (frames 39-43), wedged (43-47), 35 N press on the
near part (47-53), then as it ends.

    python runs/tests/viz_booth18.py [--spawn]
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slab_calib as sc                                     # noqa: E402

TAKE = "2026-11-28_17-04-33_booth_18"
DEPTH = Path.home() / "gm461_recordings/_depth" / TAKE
FRAMES = Path.home() / "gm461_recordings/_frames" / TAKE
FPS = 8.0
INNER, RIM, CAVITY = np.array([1.21, 0.5175]) / 2, 0.05, 0.116


def t_of(frame):
    return frame / FPS


def tray_lines():
    boxes = []
    for (hx, hy), z in (((INNER[0] + RIM, INNER[1] + RIM), 0.0), ((INNER[0], INNER[1]), 0.0), ((INNER[0], INNER[1]), -CAVITY)):
        boxes.append([(-hx, -hy, z), (hx, -hy, z), (hx, hy, z), (-hx, hy, z), (-hx, -hy, z)])
    return boxes


def recorded():
    clouds = np.load(DEPTH / "clouds.npz")
    tray = json.loads((DEPTH / "tray.json").read_text())
    R, t = np.array(tray["R"]), np.array(tray["t"])
    heights = np.load(DEPTH / "heights.npz")
    return clouds, R, t, heights


def bands(zmap, xs, ys, offset=0.0):
    """Mean heights of the near, middle and far bands over the middle of the cavity (cm above the rim)."""
    mid = np.abs(xs) < 0.40
    out = {}
    for name, lo, hi in (("near", -INNER[1], -INNER[1] + 0.08), ("middle", -0.06, 0.06), ("far", INNER[1] - 0.08, INNER[1])):
        sel = (ys >= lo) & (ys < hi)
        out[name] = 100 * (np.nanmean(zmap[mid][:, sel]) - offset)
    return out


def simulate():
    """Run the sim sequence; return a list of (phase, fraction, surface points, band heights)."""
    se = sc.setup("full", 250.0, 10, 2.0)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    env.reachable = lambda x, y: True
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = 1.3
    sc.hands(env, sp, 35.0)
    mujoco.mj_resetData(m, d)
    rim_z = env.seated_z + sp.DEPTH / 2
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0], sp.TARGET[1] - 0.15, env.on_rails + 0.02, 1, 0, 0, 0)
    env._park()
    mujoco.mj_step(m, d, nstep=2000)
    slab_bodies = set(env.slab_bodies.tolist())
    gx, gy = np.arange(-0.60, 0.601, 0.02), np.arange(-0.44, 0.401, 0.02)

    def surface():
        mujoco.mj_forward(m, d)
        pts, zmap = [], np.full((len(gx), len(gy)), np.nan)
        geom = np.zeros(1, np.int32)
        for i, x in enumerate(gx):
            for j, y in enumerate(gy):
                dist = mujoco.mj_ray(m, d, np.array([x, sp.TARGET[1] + y, rim_z + 0.8]), np.array([0, 0, -1.0]), None, 1, -1, geom)
                if dist >= 0 and m.geom_bodyid[geom[0]] in slab_bodies:
                    z = rim_z + 0.8 - dist - rim_z
                    pts.append((x, y, z))
                    zmap[i, j] = z
        return np.array(pts), bands(zmap, gx, gy)

    def hands():
        return np.array([d.xpos[m.geom_bodyid[g]] - (sp.TARGET[0], sp.TARGET[1], rim_z) for g in env.hand_geoms])

    snaps = [("settled", 0.0, *surface(), hands())]
    for phase, sweeps in (("push", None), ("press", None), ("press 2", None)):
        frames, count = [], [0]
        orig = mujoco.mj_step

        def step(model, data, nstep=1):
            orig(model, data, nstep=nstep)
            count[0] += 1
            if count[0] % 12 == 0:
                frames.append((surface(), hands()))
        se.mujoco.mj_step = step
        if phase == "push":
            near = d.qpos[env.slab_q + 1] - sp.SLAB[1]
            env.sweep_both([(x, near - 0.04, sp.SIDE_HEIGHT, np.pi / 2, 0.15) for x in (-0.25, 0.25)], ["move", "move"])
        else:
            y = d.qpos[env.slab_q + 1] - sp.SLAB[1] + 0.08
            env.sweep_both([(x, y, -0.08, 0.0, 0.001) for x in (-0.25, 0.25)], ["move", "move"])
        se.mujoco.mj_step = orig
        for k, ((pts, b), h) in enumerate(frames):
            snaps.append((phase, (k + 1) / len(frames), pts, b, h))
        snaps.append((f"after {phase}", 0.0, *surface(), hands()))
    print("sim outcome:", env.outcome())
    return snaps


def main():
    clouds, R, t, heights = recorded()
    rr.init("booth_18 recorded vs sim", spawn="--spawn" in sys.argv)
    out = DEPTH / "booth18_vs_sim.rrd"
    if "--spawn" not in sys.argv:
        rr.save(out)
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(
        rrb.Spatial3DView(origin="/world", name="tray frame: recorded depth (grey) vs sim slab (orange)"),
        rrb.Vertical(rrb.Spatial2DView(origin="/video", name="colour video"),
                     rrb.TimeSeriesView(origin="/heights", name="band heights, cm above the rim (recorded vs sim)")),
        column_shares=[3, 2])))
    rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("/world/tray", rr.LineStrips3D(tray_lines(), colors=[(80, 200, 80), (230, 180, 0), (200, 80, 80)]), static=True)
    zrec, xs, ys, hframes = heights["z"], heights["x"], heights["y"], list(heights["frames"])
    rim = np.abs(np.abs(ys) - 0.284) < 0.015
    offset = np.nanmedian(zrec[:, np.abs(xs) < 0.40][:, :, rim])
    for i, frame in enumerate(clouds["frames"]):
        rr.set_time("recording", duration=t_of(int(frame)))
        xyz = clouds["xyz"][i].reshape(-1, 3).astype(np.float32)
        ir = clouds["ir"][i].reshape(-1)
        ok = np.isfinite(xyz).all(1)
        local = (xyz[ok] - t) @ R
        local[:, 2] -= offset
        box = (np.abs(local[:, 0]) < 1.0) & (local[:, 1] > -1.1) & (local[:, 1] < 0.7) & (local[:, 2] > -0.9) & (local[:, 2] < 1.3)
        grey = ir[ok][box]
        rr.log("/world/recorded", rr.Points3D(local[box], colors=np.c_[grey, grey, grey], radii=0.004))
        jpg = FRAMES / f"{int(frame):03d}.jpg"
        if jpg.exists():
            rr.log("/video", rr.EncodedImage(path=jpg))
        if int(frame) in hframes:
            for name, v in bands(zrec[hframes.index(int(frame))], xs, ys, offset).items():
                rr.log(f"/heights/recorded/{name}", rr.Scalars(v))
    windows = {"settled": (24, 39), "push": (39, 43), "after push": (43, 47), "press": (47, 50), "after press": (50, 50),
               "press 2": (50, 53), "after press 2": (53, 61)}
    for phase, fraction, pts, b, hands in simulate():
        start, end = windows[phase]
        frame = start + fraction * (end - start)
        holds = phase.startswith(("settled", "after"))
        for f in (np.arange(start, end + 0.01, 1.0) if holds else [frame]):
            rr.set_time("recording", duration=t_of(f))
            rr.log("/world/sim_slab", rr.Points3D(pts, colors=(255, 140, 0), radii=0.008))
            rr.log("/world/sim_hands", rr.Boxes3D(centers=hands, half_sizes=[(0.045, 0.045, 0.06)] * len(hands), colors=(90, 160, 255)))
            for name, v in b.items():
                rr.log(f"/heights/sim/{name}", rr.Scalars(v))
            rr.log("/world/phase", rr.TextDocument(f"sim: {phase}"))
    if "--spawn" not in sys.argv:
        print(out)


if __name__ == "__main__":
    main()

"""Render the calibrated candidate next to the current model: square on the rails; 3 cm too close and 3 deg
after the two-hand push; after a 20 N press. Views from the tray's end (cross-section) and from the robot."""
import sys, numpy as np, mujoco
from PIL import Image, ImageDraw
sys.path.insert(0, "runs/tests")
import slab_calib as sc

def frames(label, give, squeeze, width, across):
    se = sc.setup(give, squeeze, width, across)
    import slab_policy as sp
    out = []
    for test in ("T1", "T2"):
        env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
        m, d = env.model, env.data
        m.geom_friction[env.tray_geoms, 0] = 1.3
        sc.hands(env, sp, 20.0)
        mujoco.mj_resetData(m, d)
        a, yaw = (0.0, 0.0) if test == "T1" else (-0.03, np.radians(3))
        d.qpos[env.slab_q:env.slab_q + 7] = (0, sp.TARGET[1] + a, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        env._park(); mujoco.mj_step(m, d, nstep=1500)
        r = mujoco.Renderer(m, 300, 440)
        def shot(caption):
            tiles = []
            for az, el, dist, look in ((0, -10, 1.0, (-0.45, sp.TARGET[1], env.on_rails - 0.06)), (90, -30, 1.8, (0, sp.TARGET[1] + 0.1, env.on_rails - 0.05))):
                cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
                r.update_scene(d, cam); im = Image.fromarray(r.render())
                ImageDraw.Draw(im).text((6, 6), f"{label}\n{caption}: {env.outcome()}", fill=(255, 255, 0)); tiles.append(im)
            out.append(tiles)
        if test == "T1":
            shot("square on the rails"); continue
        y = d.qpos[env.slab_q + 1] - sp.SLAB[1] - 0.04
        env.sweep_both([(x, y, sp.SIDE_HEIGHT, np.pi / 2, 0.10) for x in (-0.25, 0.25)], ["move", "move"]); shot("3 cm close + push")
        y = min(d.qpos[env.slab_q + 1] - sp.SLAB[1] + 0.06, sp.front_span(0.25)[1] - sp.HALF_BLOCK - 0.005)
        env.sweep_both([(x, y, -0.08, 0.0, 0.001) for x in (-0.25, 0.25)], ["move", "move"]); shot("then 20 N press")
        r.close()
    return out

if __name__ == "__main__":
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(2) as pool:
        rows = pool.starmap(frames, [("current model", "full", 60.0, -4, 0.7), ("candidate: across x2, edges 250, +6 mm", "full", 250.0, 6, 2.0)])
    S = Image.new("RGB", (440 * 4, 300 * 3))
    for c, row in enumerate(rows):
        for i, (a, b) in enumerate(row):
            S.paste(a, (880 * c, 300 * i)); S.paste(b, (880 * c + 440, 300 * i))
    S.save("runs/tests/calib_compare.png")

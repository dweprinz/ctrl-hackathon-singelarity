"""Render the booth_18 replay push (slab 15 cm too close, two block hands push the near face 15 cm) at
timber friction 1.5 and 2.0, from the tray's end, at 5 moments."""
import sys, numpy as np, mujoco
from PIL import Image, ImageDraw
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slab_calib as sc

def run(mu):
    se = sc.setup("full", 250.0, 6, 2.0)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
    env.reachable = lambda x, y: True
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = mu
    sc.hands(env, sp, 20.0)
    mujoco.mj_resetData(m, d)
    rim = env.seated_z + sp.DEPTH / 2
    d.qpos[env.slab_q:env.slab_q + 7] = (0, sp.TARGET[1] - 0.15, env.on_rails + 0.02, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=2000)
    r = mujoco.Renderer(m, 320, 480)
    shots, count = [], [0]
    def snap(label):
        cam = mujoco.MjvCamera(); cam.lookat[:] = (0.25, sp.TARGET[1] - 0.05, rim); cam.distance, cam.azimuth, cam.elevation = 1.1, 0, -8
        r.update_scene(d, cam); im = Image.fromarray(r.render())
        hand = d.xpos[m.geom_bodyid[env.hand_geoms[1]]]
        ImageDraw.Draw(im).text((6, 6), f"mu {mu}: {label}\nhand y {100*(hand[1]-sp.TARGET[1]):+.0f} cm z {100*(hand[2]-rim):+.0f} cm; slab y {100*(d.qpos[env.slab_q+1]-sp.TARGET[1]):+.1f}", fill=(255, 255, 0))
        shots.append(im)
    snap("settled")
    orig = mujoco.mj_step
    def step(model, data, nstep=1):
        orig(model, data, nstep=nstep); count[0] += 1
        if count[0] in (40, 70, 100, 130): snap(f"tick {count[0]}")
    se.mujoco.mj_step = step
    near = d.qpos[env.slab_q + 1] - sp.SLAB[1]
    env.sweep_both([(x, near - 0.04, sp.SIDE_HEIGHT, np.pi / 2, 0.15) for x in (-0.25, 0.25)], ["move", "move"])
    se.mujoco.mj_step = orig
    snap("after")
    return shots

if __name__ == "__main__":
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(2) as pool:
        rows = pool.map(run, (1.5, 2.0))
    S = Image.new("RGB", (480 * 6, 320 * 2))
    for i, row in enumerate(rows):
        for j, im in enumerate(row[:6]):
            S.paste(im, (480 * j, 320 * i))
    S.save("runs/tests/render_push18.png")

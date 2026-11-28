"""Frames of the palm drag away on a near-edge-up slab (side view across the tray + view along it)."""
import numpy as np, mujoco
from PIL import Image, ImageDraw
import slab_env as se, slab_policy as sp
env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
m, d = env.model, env.data
m.geom_friction[env.tray_geoms, 0] = 1.3
for u in env.hands_u: m.actuator_forcerange[u[2]] = (-40, 40)
mujoco.mj_resetData(m, d)
d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0], sp.TARGET[1] - 0.03, env.on_rails + 0.01, 1, 0, 0, 0)
env._park()
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
for g, n in enumerate(names):
    if m.geom_group[g] == 3:
        m.geom_rgba[g] = (0.95, 0.75, 0.25, 1) if n.startswith(("base_", "pad_")) else (0.5, 0.5, 0.5, 1)
        if "long_rail_-1" in n: m.geom_rgba[g] = (0.9, 0.3, 0.3, 1)
        if "long_rail_1" in n: m.geom_rgba[g] = (0.3, 0.8, 0.3, 1)
    if "end_rail_-1" in n or (m.geom_group[g] in (0, 1, 2) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH): m.geom_rgba[g, 3] = 0
for h in ("hand", "hand2"): m.geom_rgba[m.geom(h).id] = (0.2, 0.5, 1.0, 1)
m.skin_rgba[:, 3] = 0
opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; opt.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 0; opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
m.vis.map.force = 0.01
r = mujoco.Renderer(m, 300, 420); rows = []; real = mujoco.mj_step; count = [0]; marks = {}
def snap(label):
    tiles = []
    for (az, dist) in ((0.0, 1.3), (90.0, 1.9)):
        cam = mujoco.MjvCamera(); cam.lookat[:] = (0, sp.TARGET[1], 0.76); cam.distance, cam.azimuth, cam.elevation = dist, az, -3.0
        r.update_scene(d, cam, opt); im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((6, 6), label, fill=(255, 255, 255)); tiles.append(im)
    rows.append(tiles)
def step(model, data, nstep=1):
    for _ in range(int(nstep)):
        real(model, data); count[0] += 1
        if count[0] in marks: snap(marks[count[0]])
mujoco.mj_step = step
mujoco.mj_step(m, d, nstep=1000); snap(f"settled: {env.outcome()}")
s = count[0]; marks.update({s + 300: "hands down on top", s + 700: "dragging away", s + 1100: "end of drag"})
near = sp.TARGET[1] - 0.03 - sp.SLAB[1]
env.sweep_both([(x, near + 0.08, sp.DEPTH - sp.TOP_DEPTH, np.pi / 2, 0.10) for x in (-0.25, 0.25)], ["move", "move"])
snap(f"after: {env.outcome()}")
W = Image.new("RGB", (840, 300 * len(rows)))
for i, t in enumerate(rows):
    for j, im in enumerate(t): W.paste(im, (420 * j, 300 * i))
W.save("runs/tests/palm_drag.png"); print("saved")

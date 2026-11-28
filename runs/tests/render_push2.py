"""Three views (top, looking along +x, looking along +y) of the near-face push, at four moments."""
import sys, numpy as np, mujoco
from PIL import Image, ImageDraw
import slab_env as se, slab_policy as sp

across, out = float(sys.argv[1]), sys.argv[2]
along = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
yaw_deg = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
env.reset(seed=0, case="toward")
m, d = env.model, env.data
m.geom_friction[env.tray_geoms, 0] = 1.3
mujoco.mj_resetData(m, d)
yaw = np.radians(yaw_deg)
d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] + across, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
env._park()
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
colour = {"near_rail": (0.9, 0.3, 0.3, 1), "far_rail": (0.3, 0.8, 0.3, 1), "end_rail": (0.6, 0.6, 0.6, 1), "backing": (0.35, 0.35, 0.4, 1)}
for g, n in enumerate(names):
    if m.geom_group[g] == 3:
        m.geom_rgba[g] = (0.95, 0.75, 0.25, 1) if n.startswith(("base_", "pad_")) else (0.5, 0.5, 0.5, 1)
        for key, c in colour.items():
            if key in n or (key == "near_rail" and "long_rail_-1" in n) or (key == "far_rail" and "long_rail_1" in n):
                m.geom_rgba[g] = c
    if "end_rail_-1" in n or (m.geom_group[g] in (0, 1, 2) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH):
        m.geom_rgba[g, 3] = 0
for h in ("hand", "hand2"):
    m.geom_rgba[m.geom(h).id] = (0.2, 0.5, 1.0, 1)
m.skin_rgba[:, 3] = 0
opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; opt.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 0
r = mujoco.Renderer(m, 300, 420)
views = {"top (robot at bottom)": (0.0, sp.TARGET[1], 0.75, 1.9, 90.0, -89.0),
         "looking along +x (robot left?)": (0.0, sp.TARGET[1], 0.76, 1.3, 0.0, -3.0),
         "looking along +y (away from robot)": (0.0, sp.TARGET[1], 0.76, 1.9, 90.0, -3.0)}
rows, real, count, snaps = [], mujoco.mj_step, [0], {}
def snap(label):
    tiles = []
    for name, (x, y, z, dist, az, el) in views.items():
        cam = mujoco.MjvCamera(); cam.lookat[:] = (x, y, z); cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(d, cam, opt); im = Image.fromarray(r.render())
        ImageDraw.Draw(im).text((6, 6), f"{label} | {name}", fill=(255, 255, 255)); tiles.append(im)
    rows.append(tiles)
def step(model, data, nstep=1):
    for _ in range(int(nstep)):
        real(model, data); count[0] += 1
        if count[0] in snaps: snap(snaps[count[0]])
mujoco.mj_step = step
mujoco.mj_step(m, d, nstep=1000); snap(f"settled ({env.outcome()})")
start = count[0]; snaps.update({start + 400: "hands down", start + 1100: "mid push", start + 1700: "end of push"})
y0 = sp.TARGET[1] + across - sp.SLAB[1] - 0.04
env.sweep_both([(-0.25, y0, sp.SIDE_HEIGHT, np.pi / 2, 0.10), (0.25, y0, sp.SIDE_HEIGHT, np.pi / 2, 0.10)], ["move", "move"])
snap(f"after ({env.outcome()})")
W = Image.new("RGB", (420 * 3, 300 * len(rows)), "black")
for i, tiles in enumerate(rows):
    for j, im in enumerate(tiles): W.paste(im, (420 * j, 300 * i))
W.save(out); print(out, "rows", len(rows), "near rail red, far rail green, slab yellow, hands blue")

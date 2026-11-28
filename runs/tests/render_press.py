"""Both hands press the near edge of a 'near edge up' slab straight down; three views at five moments."""
import sys, numpy as np, mujoco
from PIL import Image, ImageDraw
import slab_env as se, slab_policy as sp

across, squeeze, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
soft = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0      # contact give of the slab's geoms, metres (0: as built)
import slab_model; slab_model.SQUEEZE_STIFFNESS = squeeze
env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
env.reset(seed=0, case="toward")
m, d = env.model, env.data
m.geom_friction[env.tray_geoms, 0] = 1.3
if soft > 0:                                                 # wool crushes at a corner: soft slab contacts
    # the trays have the higher contact priority, so their parameters govern slab-tray contacts
    m.geom_solimp[env.tray_geoms] = (0.3, 0.95, soft, 0.5, 2)
    m.geom_solref[env.tray_geoms] = (0.02, 1.0)
for u in env.hands_u: m.actuator_forcerange[u[2]] = (-22, 22)
mujoco.mj_resetData(m, d)
d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0], sp.TARGET[1] + across, env.on_rails + 0.01, 1, 0, 0, 0)
env._park()
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
for g, n in enumerate(names):
    if m.geom_group[g] == 3:
        m.geom_rgba[g] = (0.95, 0.75, 0.25, 1) if n.startswith(("base_", "pad_")) else (0.5, 0.5, 0.5, 1)
        if "long_rail_-1" in n: m.geom_rgba[g] = (0.9, 0.3, 0.3, 1)
        if "long_rail_1" in n: m.geom_rgba[g] = (0.3, 0.8, 0.3, 1)
    if "end_rail_-1" in n or (m.geom_group[g] in (0, 1, 2) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH):
        m.geom_rgba[g, 3] = 0
for h in ("hand", "hand2"): m.geom_rgba[m.geom(h).id] = (0.2, 0.5, 1.0, 1)
m.skin_rgba[:, 3] = 0
opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; opt.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 0; opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
m.vis.map.force = 0.01
r = mujoco.Renderer(m, 300, 420)
views = {"across (far wall left)": (0.0, sp.TARGET[1], 0.76, 1.3, 0.0, -3.0), "along": (0.0, sp.TARGET[1], 0.76, 1.9, 90.0, -3.0)}
rows = []
def snap(label):
    tiles = []
    for name, (x, y, z, dist, az, el) in views.items():
        cam = mujoco.MjvCamera(); cam.lookat[:] = (x, y, z); cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(d, cam, opt); im = Image.fromarray(r.render())
        ImageDraw.Draw(im).text((6, 6), f"{label} | {name}", fill=(255, 255, 255)); tiles.append(im)
    rows.append(tiles)
mujoco.mj_step(m, d, nstep=1000); snap(f"settled: {env.outcome()}")
near_face = sp.TARGET[1] + across - sp.SLAB[1]
xy = [(-0.25, near_face + 0.06), (0.25, near_face + 0.06)]
top = env.park + se.HAND[2]
for (x, y), q, u in zip(xy, env.hands_q, env.hands_u):         # hands above the press points
    d.qpos[q] = d.ctrl[u] = (x, y, top)
def run(seconds, z):
    for (x, y), u in zip(xy, env.hands_u): d.ctrl[u] = (x, y, z)
    mujoco.mj_step(m, d, nstep=int(seconds / m.opt.timestep))
# hand z is relative to the rim, at the hand block's centre: underside height + HAND[2]
run(0.6, 0.25 + se.HAND[2]); snap("hands above the near edge")
run(1.0, -0.03 + se.HAND[2]); snap("pressing (underside target 3 cm below the rim)")
run(1.5, -0.03 + se.HAND[2]); snap(f"held 2.5 s: {env.outcome()}")
run(0.6, top); snap(f"hands lifted: {env.outcome()}")
squeezes = [d.qpos[m.jnt_qposadr[j]] for j in range(m.njnt) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("squeeze_")]
W = Image.new("RGB", (420 * 2, 300 * len(rows)), "black")
for i, tiles in enumerate(rows):
    for j, im in enumerate(tiles): W.paste(im, (420 * j, 300 * i))
W.save(out); print(out, env.outcome(), "max squeeze mm", round(1000 * max(map(abs, squeezes)), 1) if squeezes else None)

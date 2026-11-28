"""Cross-section frames of the near-face push on a slab lying 'near edge up'."""
import sys, numpy as np, mujoco
from PIL import Image, ImageDraw
import slab_env as se, slab_policy as sp

across, out = float(sys.argv[1]), sys.argv[2]
env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
env.reset(seed=0, case="toward")
m, d = env.model, env.data
m.geom_friction[env.tray_geoms, 0] = 1.3
mujoco.mj_resetData(m, d)
d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0], sp.TARGET[1] + across, env.on_rails + 0.01, 1, 0, 0, 0)
env._park()
# show physics shapes: collision boxes (group 3) on, visual tray mesh and the slab skin off, near end rail off
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
for g, n in enumerate(names):
    if m.geom_group[g] == 3:
        m.geom_rgba[g] = (0.85, 0.65, 0.2, 1) if n.startswith(("base_", "pad_")) else (0.55, 0.5, 0.42, 1)
    if "end_rail_-1" in n or (m.geom_group[g] in (1, 2) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH):
        m.geom_rgba[g, 3] = 0
for h in ("hand", "hand2"):
    m.geom_rgba[m.geom(h).id] = (0.3, 0.55, 0.95, 1)
m.skin_rgba[:, 3] = 0
if m.nmat: m.mat_rgba[:, 3] = np.where(np.arange(m.nmat) >= 0, m.mat_rgba[:, 3], 0)
opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; opt.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 0
r = mujoco.Renderer(m, 360, 520)
cam = mujoco.MjvCamera(); cam.lookat[:] = (0.0, sp.TARGET[1], 0.76); cam.distance = 1.05; cam.azimuth, cam.elevation = 0.0, -4.0
frames, labels, real = [], [], mujoco.mj_step
count = [0]
def snap(label):
    r.update_scene(d, cam, opt); frames.append(Image.fromarray(r.render())); labels.append(label)
def step(model, data, nstep=1):
    for _ in range(int(nstep)):
        real(model, data); count[0] += 1
        if count[0] % 450 == 0: snap(f"t={data.time:.1f}s")
mujoco.mj_step = step
mujoco.mj_step(m, d, nstep=1000)
snap(f"settled: {env.outcome()}")
y0 = sp.TARGET[1] + across - sp.SLAB[1] - 0.06
env.sweep_both([(-0.25, y0, sp.SIDE_HEIGHT, np.pi / 2, 0.12), (0.25, y0, sp.SIDE_HEIGHT, np.pi / 2, 0.12)], ["move", "move"])
snap(f"after push: {env.outcome()}")
keep = [0] + list(np.linspace(1, len(frames) - 2, 6).astype(int)) + [len(frames) - 1]
W = Image.new("RGB", (520 * 4, 360 * 2), "white")
for k, i in enumerate(keep[:8]):
    im = frames[i].copy(); ImageDraw.Draw(im).text((8, 8), labels[i], fill=(255, 255, 0))
    W.paste(im, ((k % 4) * 520, (k // 4) * 360))
W.save(out); print(out, len(frames), "frames")

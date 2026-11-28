"""Seating by a two-hand press for lined-up-but-off slabs, and side effects of soft slab-tray contacts."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
import slab_env as se, slab_policy as sp

def make(squeeze, soft, friction=1.3):
    import slab_model; slab_model.SQUEEZE_STIFFNESS = squeeze
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    m = env.model
    m.geom_friction[env.tray_geoms, 0] = friction
    for u in env.hands_u: m.actuator_forcerange[u[2]] = (-22, 22)
    if soft > 0:
        m.geom_solimp[env.tray_geoms] = (0.3, 0.95, soft, 0.5, 2)
        m.geom_solref[env.tray_geoms] = (0.02, 1.0)
    return env

def place(env, along, across, yaw_deg, z_extra=0.01):
    m, d = env.model, env.data
    mujoco.mj_resetData(m, d)
    yaw = np.radians(yaw_deg)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] + across, env.on_rails + z_extra, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park()
    mujoco.mj_step(m, d, nstep=1000)

def press(task):
    squeeze, soft, along, across, yaw_deg = task
    env = make(squeeze, soft); m, d = env.model, env.data
    place(env, along, across, yaw_deg)
    before = env.outcome()
    near_face = sp.TARGET[1] + across - sp.SLAB[1]
    xy = [(-0.25, near_face + 0.06), (0.25, near_face + 0.06)]
    for (x, y), q, u in zip(xy, env.hands_q, env.hands_u): d.qpos[q] = d.ctrl[u] = (x, y, env.park + se.HAND[2])
    for z, t in ((0.25 + se.HAND[2], 0.6), (-0.03 + se.HAND[2], 2.5), (env.park + se.HAND[2], 0.6)):
        for (x, y), u in zip(xy, env.hands_u): d.ctrl[u] = (x, y, z)
        mujoco.mj_step(m, d, nstep=int(t / m.opt.timestep))
    return task, before, env.outcome()

def side_effects(task):
    squeeze, soft = task
    env = make(squeeze, soft); m, d = env.model, env.data
    # resting: slab across both long rails of tray 1 turned 12 deg (it cannot fall in): how far it sinks
    place(env, 0.0, 0.0, 12)
    rest = float(env.heights().mean()) * 100 - 11.6
    # tilt along the rail (the rig's 54 deg test): slab centre line on the near rail, one end on the end rail
    mujoco.mj_resetData(m, d)
    x = sp.TARGET[0] - (sp.TRAY["inner_length"] / 2 + 0.025) + sp.SLAB[0] + 0.30
    y = sp.TARGET[1] - sp.SLAB[1] - 0.025
    d.qpos[env.slab_q:env.slab_q + 7] = (x, y, env.on_rails + 0.01, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=1000)
    start = d.xpos[env.slab, :2].copy(); t = 0.0; angle = None
    while t < 28:
        a = np.radians(min(84.0, 3.0 * t)); m.opt.gravity[:] = (-9.81 * np.sin(a), 0, -9.81 * np.cos(a))
        mujoco.mj_step(m, d); t += m.opt.timestep
        if np.linalg.norm(d.xpos[env.slab, :2] - start) > 0.05: angle = round(float(np.degrees(a)), 1); break
    return task, round(rest, 2), angle

if __name__ == "__main__":
    settings = [(0, 0.02), (60, 0.02), (250, 0.02), (60, 0.03)]
    offsets = [(0, a, 0) for a in (-0.01, -0.02, -0.03, -0.04)] + [(0.01, -0.02, 0), (0.02, -0.02, 0), (0.04, -0.02, 0),
               (0, -0.02, 1), (0, -0.02, 2), (0, -0.02, 4), (0, 0.005, 0)]
    with Pool(20) as pool:
        side = pool.map(side_effects, settings + [(0, 0.0)])
        res = pool.map(press, [(s, f, *o) for s, f in settings for o in offsets])
    print("side effects (squeeze N/m, contact give m): resting sink on rails cm (negative = sunk), tilt-along slide angle (rig 54)")
    for task, rest, angle in side: print("  ", task, rest, angle)
    print("press results: seated? per offset (along cm, across cm, yaw deg)")
    for s, f in settings:
        row = [r for r in res if r[0][:2] == (s, f)]
        cells = "  ".join(f"{100*t[2]:+.0f}/{100*t[3]:+.1f}/{t[4]:+d}:{'Y' if after == 'seated' else ('n' if after != 'off' else 'OFF')}" for t, b, after in row)
        print(f"  squeeze {s:3d} give {f}: {sum(a == 'seated' for _, _, a in row)}/{len(row)}  {cells}")

"""Once the far edge is in, push the near face against the far wall (two hands), then press: does it square and seat?"""
import sys, numpy as np, mujoco
from multiprocessing import Pool
import slab_env as se, slab_policy as sp

def trial(task):
    along, across, yaw_deg, mode = task
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = 1.3
    for u in env.hands_u: m.actuator_forcerange[u[2]] = (-22, 22); m.actuator_forcerange[u[:2]] = (-25, 25)
    mujoco.mj_resetData(m, d)
    yaw = np.radians(yaw_deg)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] + across, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park(); mujoco.mj_step(m, d, nstep=1000)
    before = (env.outcome(), *[round(float(v), 1) for v in (100 * env.pose()[0][0], 100 * env.pose()[0][1], np.degrees(env.pose()[1]))])
    def hands(xy, z_list):
        for (x, y), q, u in zip(xy, env.hands_q, env.hands_u): d.qpos[q] = d.ctrl[u] = (x, y, env.park + se.HAND[2])
        for target, t in z_list:
            for k, u in enumerate(env.hands_u): d.ctrl[u] = target(k)
            mujoco.mj_step(m, d, nstep=int(t / m.opt.timestep))
    near = sp.TARGET[1] + across - sp.SLAB[1]
    xs = (-0.25, 0.25)
    if mode in ("square", "square+press"):           # come down 4 cm in front of the near face, push 10 cm away
        y0 = near - 0.04
        hands([(x, y0) for x in xs], [(lambda k: (xs[k], y0, 0.25 + se.HAND[2]), 0.5), (lambda k: (xs[k], y0, sp.SIDE_HEIGHT + se.HAND[2]), 0.6),
                                      (lambda k: (xs[k], y0 + 0.10, sp.SIDE_HEIGHT + se.HAND[2]), 1.5), (lambda k: (xs[k], y0 + 0.10, env.park + se.HAND[2]), 0.6)])
    if mode in ("press", "square+press"):
        ny = sp.TARGET[1] + env.pose()[0][1] - sp.SLAB[1] + 0.06
        hands([(x, ny) for x in xs], [(lambda k: (xs[k], ny, 0.25 + se.HAND[2]), 0.5), (lambda k: (xs[k], ny, -0.03 + se.HAND[2]), 2.5),
                                      (lambda k: (xs[k], ny, env.park + se.HAND[2]), 0.6)])
    after = (env.outcome(), *[round(float(v), 1) for v in (100 * env.pose()[0][0], 100 * env.pose()[0][1], np.degrees(env.pose()[1]))])
    return task, before, after

if __name__ == "__main__":
    starts = [(0, -0.03, 0), (0, -0.04, 0), (0, -0.03, 2), (0, -0.03, 4), (0.01, -0.03, 0), (0.02, -0.03, 2), (0, -0.02, 3)]
    tasks = [(*s, mode) for mode in ("press", "square", "square+press") for s in starts]
    with Pool(21) as pool:
        for task, b, a in pool.map(trial, tasks):
            print(f"{task[3]:13s} start along {100*task[0]:+.0f} across {100*task[1]:+.0f} yaw {task[2]:+d} | settled {b[0]:13s} ({b[1]:+.1f}, {b[2]:+.1f}, {b[3]:+.1f}) -> {a[0]:13s} ({a[1]:+.1f}, {a[2]:+.1f}, {a[3]:+.1f})")

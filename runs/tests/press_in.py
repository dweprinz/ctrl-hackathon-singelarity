"""Squeezable mix slab, lined up but too close: settle, then push the near face away, or press the near edge down."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
import slab_env as se, slab_policy as sp

def trial(task):
    across, along, yaw_deg, how, friction = task
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = friction
    for u in env.hands_u: m.actuator_forcerange[u[2]] = (-22, 22); m.actuator_forcerange[u[:2]] = (-25, 25)
    mujoco.mj_resetData(m, d)
    yaw = np.radians(yaw_deg)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] + across, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park()
    mujoco.mj_step(m, d, nstep=1000)
    before = env.outcome()
    near_face = sp.TARGET[1] + across - sp.SLAB[1]
    if how == "push":
        sweeps, roles = [(-0.25, near_face - 0.06, sp.SIDE_HEIGHT, np.pi / 2, 0.12), (0.25, near_face - 0.06, sp.SIDE_HEIGHT, np.pi / 2, 0.12)], ["move", "move"]
    else:   # press: both hands come down on top 6 cm inside the near edge and press there
        top = sp.DEPTH - sp.TOP_DEPTH
        sweeps, roles = [(-0.25, near_face + 0.06, top, np.pi / 2, 0.0), (0.25, near_face + 0.06, top, np.pi / 2, 0.0)], ["hold", "hold"]
    if before != "seated":
        env.sweep_both(sweeps, roles)
    return across, along, yaw_deg, how, friction, before, env.outcome(), round(float(env.heights().max()) * 100, 1)

if __name__ == "__main__":
    tasks = [(a, 0.0, 0, how, 1.3) for how in ("push", "press") for a in (-0.01, -0.02, -0.03, -0.04)]
    tasks += [(-0.02, al, y, "press", 1.3) for al, y in ((0.01, 0), (0.02, 0), (0.0, 1), (0.0, 2), (0.0, 4))]
    tasks += [(-0.02, 0.0, 0, "press", mu) for mu in (1.1, 1.5)]
    with Pool(12) as pool:
        for r in pool.map(trial, tasks):
            print(f"{r[3]:5s} across {100*r[0]:+.0f} along {100*r[1]:+.0f} yaw {r[2]:+d} mu {r[4]}: {r[5]:13s} -> {r[6]:13s} highest edge {r[7]:+.1f} cm")

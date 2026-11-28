"""After the squaring push leaves one end on the end rail, press near that end (as far out as the arms reach)."""
import numpy as np, mujoco
from multiprocessing import Pool
import slab_env as se, slab_policy as sp

def trial(task):
    along, yaw_deg, press_xs = task
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = 1.3
    for u in env.hands_u: m.actuator_forcerange[u[2]] = (-22, 22); m.actuator_forcerange[u[:2]] = (-25, 25)
    mujoco.mj_resetData(m, d)
    yaw = np.radians(yaw_deg)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] - 0.03, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park(); mujoco.mj_step(m, d, nstep=1000)
    def hands(xs, ys, z_seq):
        for x, y, q, u in zip(xs, ys, env.hands_q, env.hands_u): d.qpos[q] = d.ctrl[u] = (x, y, env.park + se.HAND[2])
        for zs, t in z_seq:
            for k, u in enumerate(env.hands_u): d.ctrl[u] = zs(k)
            mujoco.mj_step(m, d, nstep=int(t / m.opt.timestep))
    y0 = sp.TARGET[1] - 0.03 - sp.SLAB[1] - 0.04; xs = (-0.25, 0.25)
    hands(xs, (y0, y0), [(lambda k: (xs[k], y0, 0.25 + se.HAND[2]), 0.5), (lambda k: (xs[k], y0, sp.SIDE_HEIGHT + se.HAND[2]), 0.6),
                          (lambda k: (xs[k], y0 + 0.10, sp.SIDE_HEIGHT + se.HAND[2]), 1.5), (lambda k: (xs[k], y0 + 0.10, env.park + se.HAND[2]), 0.6)])
    after_square = env.outcome()
    if press_xs:
        py = sp.TARGET[1] + env.pose()[0][1]                    # across the middle of the slab
        hands(press_xs, (py, py), [(lambda k: (press_xs[k], py, 0.25 + se.HAND[2]), 0.5), (lambda k: (press_xs[k], py, -0.03 + se.HAND[2]), 2.5),
                                   (lambda k: (press_xs[k], py, env.park + se.HAND[2]), 0.6)])
    return task, after_square, env.outcome(), round(100 * float(env.heights().max()), 1)

if __name__ == "__main__":
    tasks = [(al, y, xs) for al in (0.01, 0.02, -0.01) for y in (0, 2) for xs in (None, (0.30, 0.40), (-0.40, -0.30))]
    with Pool(18) as pool:
        for task, sq, after, h in pool.map(trial, tasks):
            print(f"along {100*task[0]:+.0f} yaw {task[1]:+d} press at {task[2]}: after square {sq:15s} -> {after:15s} highest edge {h:+.1f} cm")

"""Human-style insertion: both hands on top near the raised near edge, pressing and sliding away (a drag on top),
against the side push; and an along drag on top for a slab shifted along the tray. Block hands, mix slab with give."""
import numpy as np, mujoco
from multiprocessing import Pool
import slab_env as se, slab_policy as sp

def run(task):
    move, along, across, yaw_deg, press = task[:5]
    depth = task[5] if len(task) > 5 else sp.TOP_DEPTH        # how far below the slab top the hand aims
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = 1.3
    for u in env.hands_u: m.actuator_forcerange[u[2]] = (-press, press); m.actuator_forcerange[u[:2]] = (-25, 25)
    mujoco.mj_resetData(m, d)
    yaw = np.radians(yaw_deg)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] + across, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park(); mujoco.mj_step(m, d, nstep=1000)
    before = env.outcome()
    near = sp.TARGET[1] + across - sp.SLAB[1]
    top = sp.DEPTH - depth
    if move == "side push away":
        sw = [(x, near - 0.04, sp.SIDE_HEIGHT, np.pi / 2, 0.10) for x in (-0.25, 0.25)]
    elif move == "palm drag away":      # on top, 8 cm inside the near edge, press and slide away
        sw = [(x, near + 0.08, top, np.pi / 2, 0.10) for x in (-0.25, 0.25)]
    else:                               # "palm drag along": on top over the middle, slide along -x by the error
        y = sp.TARGET[1] + across
        sw = [(x, y, top, np.pi, max(0.03, abs(along) + 0.01)) for x in (-0.25, 0.25)]
    env.sweep_both(sw, ["move", "move"])
    o, yw = env.pose()
    return task, before, env.outcome(), round(100 * o[0], 1), round(100 * o[1], 1), round(float(np.degrees(yw)), 1)

if __name__ == "__main__":
    tasks = []
    for press in (22.0, 40.0):
        for depth in (0.08, 0.12):              # aim well below the surface: the force limit sets the press
            tasks += [("palm drag away", 0.0, a, y, press, depth) for a, y in ((-0.02, 0), (-0.03, 0), (-0.04, 0), (-0.03, 2))]
            tasks += [("palm drag along", al, 0.0, 0, press, depth) for al in (0.02, 0.04)]
    with Pool(22) as pool:
        for task, b, a, al, ac, yw in pool.map(run, tasks):
            print(f"{task[0]:16s} press {task[4]:.0f} N aim {100*task[5]:.0f} cm deep | start along {100*task[1]:+.0f} across {100*task[2]:+.0f} yaw {task[3]:+d}: {b:13s} -> {a:15s} ({al:+.1f}, {ac:+.1f}, {yw:+.1f})")

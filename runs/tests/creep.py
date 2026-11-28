"""Creep of a slab left alone: on the rig a coarse slab resting with one end on the end rail does not slide
into the tray (user, 2026-11-28), while the sim slab crept 4 -> 3 cm along in scene 6 of viz/slab_states.py.
Soft contacts (the tray give) soften friction too; MuJoCo's impratio stiffens friction against the normal
direction. Measure the along drift over 10 s for impratio x timber friction x tray give."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
sys.path.insert(0, "runs/tests")

def run(task):
    impratio, mu, give, along = task[:4]
    drop = task[4] if len(task) > 4 else 0.01           # placed this far above the rails
    import slab_calib as sc
    se = sc.setup(give, 250.0, 6, 2.0)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.opt.impratio = impratio
    m.geom_friction[env.tray_geoms, 0] = mu
    mujoco.mj_resetData(m, d)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1], env.on_rails + drop, 1, 0, 0, 0)
    env._park()
    trace = []
    for second in range(12):
        mujoco.mj_step(m, d, nstep=500)
        trace.append(100 * (d.qpos[env.slab_q] - sp.TARGET[0]))
    return task, trace, env.outcome()

if __name__ == "__main__":
    tasks = [(i, mu, g, a) for a in (0.04, 0.01) for g in ("full",) for mu in (1.3, 2.0) for i in (10.0, 30.0, 100.0)] + \
            [(10.0, 1.3, "none", 0.04)]
    if "--range" in sys.argv:                           # where between 1.3 and 2.0 does the creep stop?
        tasks = [(10.0, mu, "full", a) for a in (0.04, 0.01) for mu in (1.4, 1.5, 1.6, 1.7, 1.8)]
    if "--gentle" in sys.argv:                          # placed 1 mm above instead of 1 cm: is the first-second slide the drop?
        tasks = [(i, mu, "full", a, 0.001) for a in (0.04, 0.01) for mu in (1.3, 2.0) for i in (10.0, 100.0)]
    with Pool(12, maxtasksperchild=1) as pool:
        for (i, mu, g, a, *rest), trace, out in pool.imap(run, tasks):
            print(f"along {100*a:.0f} cm, impratio {i:5.0f}, timber {mu}, give {g:4}: along at 1 s {trace[1]:+.2f}, 4 s {trace[3]:+.2f}, "
                  f"12 s {trace[-1]:+.2f} cm; last 8 s drift {trace[-1] - trace[3]:+.2f} cm; {out}")

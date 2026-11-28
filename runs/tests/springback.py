"""After the booth_18 push (slab 15 cm too close, pushed 15 cm by two block hands) the sim slab at timber
friction 2.0 springs back ~8 cm when the hands let go; the recorded one stays. Which stored energy does it?
Variants: calibrated baseline; edge squeeze damped 20x; no squeeze; no tray give; both off."""
import sys, numpy as np, mujoco
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent))

def run(task):
    name, give, squeeze, damp, mu = task
    import slab_calib as sc
    se = sc.setup(give, squeeze, 6, 2.0)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
    env.reachable = lambda x, y: True
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = mu
    sc.hands(env, sp, 20.0)
    squeeze_dofs = [m.jnt_dofadr[j] for j in range(m.njnt) if (m.joint(j).name or "").startswith("squeeze_")]
    m.dof_damping[squeeze_dofs] *= damp
    mujoco.mj_resetData(m, d)
    d.qpos[env.slab_q:env.slab_q + 7] = (0, sp.TARGET[1] - 0.15, env.on_rails + 0.02, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=2000)
    ys, count = [], [0]
    orig = mujoco.mj_step
    def step(model, data, nstep=1):
        orig(model, data, nstep=nstep); ys.append(100 * (data.qpos[env.slab_q + 1] - sp.TARGET[1]))
    se.mujoco.mj_step = step
    near = d.qpos[env.slab_q + 1] - sp.SLAB[1]
    env.sweep_both([(x, near - 0.04, sp.SIDE_HEIGHT, np.pi / 2, 0.15) for x in (-0.25, 0.25)], ["move", "move"])
    se.mujoco.mj_step = orig
    mujoco.mj_step(m, d, nstep=1000)
    final = 100 * (d.qpos[env.slab_q + 1] - sp.TARGET[1])
    return name, min(ys, key=lambda v: abs(v)), final, env.outcome()

if __name__ == "__main__":
    tasks = [("calibrated", "full", 250.0, 1.0, 2.0), ("squeeze damped x20", "full", 250.0, 20.0, 2.0),
             ("no squeeze", "full", 0.0, 1.0, 2.0), ("no tray give", "none", 250.0, 1.0, 2.0),
             ("no give, no squeeze", "none", 0.0, 1.0, 2.0), ("calibrated, mu 1.5", "full", 250.0, 1.0, 1.5)]
    with Pool(6, maxtasksperchild=1) as pool:
        for name, best, final, out in pool.map(run, tasks):
            print(f"{name:22} closest to centre during push {best:+5.1f} cm; after release {final:+5.1f} cm; {out}")

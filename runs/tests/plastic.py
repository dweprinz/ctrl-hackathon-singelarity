"""Can lossy hinges (plastic wool) remove both symptoms at timber 1.3-1.5? (a) after the booth_18 push the
sim slab springs back (real one stays); (b) a slab 1 or 4 cm off along loses its raised end off the end
rail within seconds (real one stays). Knobs on the slab's bending hinges (bend_*, cross_*): damping
times k, and dry friction (MuJoCo frictionloss, N m) that holds a bend where it is."""
import sys, numpy as np, mujoco
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent))

def lossy(env, damp, floss):
    m = env.model
    dofs = [m.jnt_dofadr[j] for j in range(m.njnt) if (m.joint(j).name or "").startswith(("bend_", "cross_"))]
    m.dof_damping[dofs] *= damp
    m.dof_frictionloss[dofs] = floss
    return len(dofs)

FIT = {"width": 6, "squeeze": 250.0}                         # slab oversize (mm) and edge squeeze (N/m), see --fit


def env_for(mu, damp, floss):
    import slab_calib as sc
    se = sc.setup("full", FIT["squeeze"], FIT["width"], 2.0)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
    env.reachable = lambda x, y: True
    env.model.geom_friction[env.tray_geoms, 0] = mu
    sc.hands(env, sp, 20.0)
    n = lossy(env, damp, floss)
    mujoco.mj_resetData(env.model, env.data)
    return se, sp, env, n

def springback(mu, damp, floss):
    se, sp, env, n = env_for(mu, damp, floss)
    m, d = env.model, env.data
    d.qpos[env.slab_q:env.slab_q + 7] = (0, sp.TARGET[1] - 0.15, env.on_rails + 0.02, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=2000)
    near = d.qpos[env.slab_q + 1] - sp.SLAB[1]
    env.sweep_both([(x, near - 0.04, sp.SIDE_HEIGHT, np.pi / 2, 0.15) for x in (-0.25, 0.25)], ["move", "move"])
    mujoco.mj_step(m, d, nstep=1000)
    after = 100 * (d.qpos[env.slab_q + 1] - sp.TARGET[1])
    y = d.qpos[env.slab_q + 1] - sp.SLAB[1] + 0.08
    env.sweep_both([(x, y, -0.08, 0.0, 0.001) for x in (-0.25, 0.25)], ["move", "move"])
    return after, env.outcome(), n

def creep(mu, damp, floss, along):
    se, sp, env, n = env_for(mu, damp, floss)
    m, d = env.model, env.data
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1], env.on_rails + 0.003, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=6000)                  # 12 s
    return 100 * (d.qpos[env.slab_q] - sp.TARGET[0]), env.outcome()

def run(task):
    mu, damp, floss = task[:3]
    if len(task) > 3:
        FIT["width"], FIT["squeeze"] = task[3], task[4]
    after, pressed, n = springback(mu, damp, floss)
    c1, o1 = creep(mu, damp, floss, 0.01)
    c4, o4 = creep(mu, damp, floss, 0.04)
    return task, after, pressed, (c1, o1), (c4, o4), n

if __name__ == "__main__":
    tasks = [(mu, k, f) for mu in (1.3, 1.5) for k, f in ((1, 0.0), (10, 0.0), (50, 0.0), (1, 0.2), (1, 0.5), (1, 1.0), (10, 0.5))]
    if "--fit" in sys.argv:                                   # wall grip from oversize and edge squeeze instead
        tasks = [(mu, 1, 0.0, w, k) for mu in (1.3, 1.5) for w in (6, 10, 14) for k in (250.0, 500.0)]
    with Pool(12, maxtasksperchild=1) as pool:
        for task, after, pressed, (c1, o1), (c4, o4), n in pool.imap(run, tasks):
            mu, k, f = task[:3]
            label = f"oversize {task[3]:2d} mm, squeeze {task[4]:.0f}" if len(task) > 3 else f"hinge damping x{k:<3} frictionloss {f:3.1f} N m"
            print(f"timber {mu}, {label}: after push {after:+5.1f} cm (real ~0), "
                  f"then 20 N press: {pressed:15} | 1 cm along -> {c1:+.2f} cm {o1:15} | 4 cm -> {c4:+.2f} cm {o4}")

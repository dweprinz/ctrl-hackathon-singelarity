"""Along correction by a drag on top: the slab is square across but shifted along, one end resting on the
end rail ('in, one end up'). Both block hands come down on the part that is in the cavity, press, and drag it
back along by the error plus 1 cm. Does it seat, and does hand friction (grip) or press force decide it?
Mix slab with tray give, timber friction 1.3, hands as far out as the front reach allows."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
import slab_env as se, slab_policy as sp

def run(task):
    mu_hand, press, along = task
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = 1.3
    m.geom_friction[env.hand_geoms, 0] = mu_hand
    for u in env.hands_u: m.actuator_forcerange[u[2]] = (-press, press); m.actuator_forcerange[u[:2]] = (-25, 25)
    mujoco.mj_resetData(m, d)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1], env.on_rails + 0.01, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=1500)
    before, start = env.outcome(), d.qpos[env.slab_q].copy()
    y = sp.front_span(0.25)[1] - sp.HALF_BLOCK - 0.005
    xs = (-0.30, 0.20) if along > 0 else (-0.20, 0.30)            # hands start a bit toward the raised end
    env.sweep_both([(x, y, -0.08, np.pi if along > 0 else 0.0, abs(along) + 0.01) for x in xs], ["move", "move"])
    mujoco.mj_step(m, d, nstep=1000)
    return mu_hand, press, along, before, 100 * (d.qpos[env.slab_q] - start), env.outcome()

if __name__ == "__main__":
    tasks = [(mu, f, a) for a in (0.02, 0.04) for f in (8, 15, 25) for mu in (0.6, 1.0, 2.0, 4.0)]
    with Pool(12) as pool:
        rows = pool.map(run, tasks)
    print(f"{'along cm':>8} {'press N':>7} {'hand mu':>7}  {'before':16} {'slab moved cm':>13}  after")
    for mu, f, a, before, moved, after in rows:
        print(f"{100*a:8.0f} {f:7} {mu:7.1f}  {before:16} {moved:13.1f}  {after}")

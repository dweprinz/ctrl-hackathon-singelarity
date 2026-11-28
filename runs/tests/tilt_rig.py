"""The rig's tilt test with the calibrated mix slab: the slab's centre line lies along a long rail, its lower
end on the end rail; the tray tilts along its length at 3 deg/s (gravity is rotated instead). The rig's slab
slid along the rails at 54 deg. Prints the angle where the slab has slid 2 cm, per timber friction."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
sys.path.insert(0, "runs/tests")

def run(mu):
    import slab_calib as sc
    se = sc.setup("full", 250.0, 6, 2.0)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = mu
    mujoco.mj_resetData(m, d)
    rail_y = sp.TARGET[1] - se.DIMS["inner_width"] / 2 - se.DIMS["rim_width"] / 2
    x0 = se.DIMS["rim_width"] / 2                             # lower (+x) end reaches onto the end rail
    d.qpos[env.slab_q:env.slab_q + 7] = (x0, rail_y, env.on_rails + 0.003, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=1500)
    start = d.qpos[env.slab_q:env.slab_q + 3].copy()
    for tick in range(int(30 / 0.05)):
        angle = np.radians(min(80.0, 3.0 * tick * 0.05))
        m.opt.gravity[:] = (9.81 * np.sin(angle), 0, -9.81 * np.cos(angle))   # +x end goes down
        mujoco.mj_step(m, d, nstep=25)
        if np.linalg.norm(d.qpos[env.slab_q:env.slab_q + 2] - start[:2]) > 0.02:
            moved = d.qpos[env.slab_q:env.slab_q + 3] - start
            return mu, np.degrees(angle), tuple(np.round(100 * moved, 1))
    return mu, None, None

if __name__ == "__main__":
    with Pool(6, maxtasksperchild=1) as pool:
        for mu, angle, moved in pool.imap(run, (1.3, 2.0)):
            print(f"timber friction {mu}: slid 2 cm at {angle if angle is None else round(angle, 1)} deg (rig: 54); moved x/y/z cm {moved}")

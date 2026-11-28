"""Does a push on the near face, away from the robot, seat a slab that is lined up but too close?"""
import sys, numpy as np, mujoco
from multiprocessing import Pool
import slab_env as se, slab_policy as sp

def trial(task):
    across, along, yaw_deg, length, friction = task
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = friction
    mujoco.mj_resetData(m, d)
    yaw = np.radians(yaw_deg)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] + across, env.on_rails + 0.01,
                                         np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park()
    mujoco.mj_step(m, d, nstep=1000)                       # settle: usually near edge up
    before = env.outcome()
    near_face = sp.TARGET[1] + across - sp.SLAB[1]
    y0 = near_face - 0.06                                  # hands come down 6 cm in front of the near face
    sweeps = [(-0.25, y0, sp.SIDE_HEIGHT, np.pi / 2, length), (0.25, y0, sp.SIDE_HEIGHT, np.pi / 2, length)]
    pose0 = env.pose()
    done = env.sweep_both(sweeps, ["move", "move"])
    pose1 = env.pose()
    moved = 100 * (pose1[0] - pose0[0])
    return across, along, yaw_deg, length, friction, before, env.outcome(), [round(float(v), 3) for v in env.heights().max(1)], done, moved.round(1)

if __name__ == "__main__":
    tasks = [(a, 0.0, 0, L, 1.3) for a in (-0.01, -0.02, -0.03, -0.04) for L in (0.08, 0.12)]
    tasks += [(-0.03, al, y, 0.12, 1.3) for al, y in ((0.01, 0), (0.02, 0), (0.0, 1), (0.0, 2))]
    tasks += [(-0.03, 0.0, 0, 0.12, mu) for mu in (1.1, 1.5)]
    with Pool(8) as pool:
        for r in pool.map(trial, tasks):
            print(f"across {100*r[0]:+.0f} cm along {100*r[1]:+.0f} cm yaw {r[2]:+d}° push {100*r[3]:.0f} cm mu {r[4]}: {r[5]:13s} -> {r[6]:13s} max edge heights {r[7]} done {r[8]} slab moved {r[9]} cm")

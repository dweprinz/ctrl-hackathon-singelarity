"""Fit the hand's grip on the slab to the human recordings: a slab lying on the rails follows a hand
dragging on top nearly 1:1 under light pressure, pulled towards the person (booth_22) or pushed away
(booth_29). Two block hands on top, pressing with a set force, drag 10 cm; we measure how far the slab
moves against how far the hands moved. Mix slab with tray give, timber friction 1.3."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
import slab_env as se, slab_policy as sp

def run(task):
    mu_hand, press, direction = task[:3]
    seam = len(task) > 3                                       # scenario 2: slab lying on the filled second tray
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2, filled_tray=seam)
    env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = 1.3
    m.geom_friction[env.hand_geoms, 0] = mu_hand
    if seam: m.geom_friction[env.installed_geoms, 0] = task[4]
    for u in env.hands_u: m.actuator_forcerange[u[2]] = (-press, press); m.actuator_forcerange[u[:2]] = (-25, 25)
    mujoco.mj_resetData(m, d)
    across = task[3] if seam else (0.06 if direction == "pull" else -0.06)            # start too far (pull back) or too close (push away)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0], sp.TARGET[1] + across, env.on_rails + 0.01, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=1000)
    start = d.qpos[env.slab_q:env.slab_q + 2].copy()
    near = sp.TARGET[1] + across - sp.SLAB[1]
    y = near + (0.14 if direction == 'pull' else 0.05)        # on top, in the near half (front reach)
    y = min(y, sp.front_span(0.25)[1] - sp.HALF_BLOCK - 0.005)  # no farther out than the arms reach
    heading = -np.pi / 2 if direction == "pull" else np.pi / 2
    hand_paths = []
    orig = mujoco.mj_step
    def step(model, data, nstep=1):                             # record where the hands actually go
        orig(model, data, nstep=nstep)
        hand_paths.extend(data.xpos[b, 1] for b in m.geom_bodyid[env.hand_geoms][:1] if data.xpos[b, 2] < env.on_rails + 0.12)  # left hand, while low
    se.mujoco.mj_step = step
    roles = env.sweep_both([(x, y, sp.DEPTH - 0.10, heading, 0.10) for x in (-0.25, 0.25)], ["move", "move"])
    se.mujoco.mj_step = orig
    moved = d.qpos[env.slab_q:env.slab_q + 2] - start
    paths = np.array(hand_paths)                                # ticks x hands x 2
    hand_travel = float(paths.max() - paths.min()) if len(paths) else 0.0
    if roles == [None, None]: return mu_hand, press, direction, abs(moved[1]), 0.0, "unreachable"
    return mu_hand, press, direction, abs(moved[1]), hand_travel, env.outcome()

if __name__ == "__main__":
    if "--seam" in sys.argv:
        tasks = [(mu, f, "pull", a, 0.8) for a in (0.20, 0.30) for f in (8, 15, 25) for mu in (1.0, 2.0, 3.0, 6.0)]
    else:
      tasks = [(mu, f, dr) for dr in ("pull", "push away") for f in (8, 15, 25) for mu in (1.0, 2.0, 3.0, 4.0, 6.0)]
    with Pool(12) as pool:
        rows = pool.map(run, tasks)
    print(f"{'direction':10} {'press N':>7} {'hand mu':>7} {'slab cm':>7} {'hand cm':>7} {'follows':>7}  outcome")
    for (mu, f, dr, slab, hand, out), t in zip(rows, tasks):
        print(f"{dr + (f' +{100*t[3]:.0f}cm' if len(t) > 3 else ''):10} {f:7} {mu:7.1f} {100*slab:7.1f} {100*hand:7.1f} {slab/max(hand,1e-3):7.0%}  {out}")

"""Calibrate what holds a slab at the tray opening against the rig: a square slab put on the rails should
stay up; a slab with its near edge up, pushed square from the near face, should sit angled and barely sink
(user, 2026-11-28, from the rig). Then: what press gets it in?

Knobs: the tray contacts' give (slab_env.TRAY_GIVE), the slab's widthwise squeeze (slab_model.SQUEEZE_STIFFNESS)
and its width against the cavity (slab_env builds it 4 mm narrower; here -4 / 0 / +6 mm).
Tests per setting: T1 square on the rails, 3 s; T2 3 cm too close and 3 deg, two-hand square push; T3 T2 then a
two-hand press on the raised near part at 20 N, then at 35 N."""
import sys, numpy as np, mujoco
from multiprocessing import Pool

FRICTION = 2.0 if "--mu2" in sys.argv else 1.3        # timber; 2.0 stops the creep the rig doesn't show
GIVES = {"full": ((0.3, 0.95, 0.02, 0.5, 2.0), (0.02, 1.0)),
         "half": ((0.6, 0.95, 0.01, 0.5, 2.0), (0.02, 1.0)),
         "none": ((0.9, 0.95, 0.001, 0.5, 2.0), (0.02, 1.0))}

def setup(give, squeeze, width_mm, across=None):
    import slab_env as se, slab_model
    se.TRAY_GIVE = {"solimp": GIVES[give][0], "solref": GIVES[give][1]}
    slab_model.SQUEEZE_STIFFNESS = squeeze                 # module defaults are the calibrated values
    slab_model.MIX_WIDTH_FACTOR = 0.7 if across is None else across   # crosswise bending, times Derck's biaxial
    original = slab_model.__dict__.setdefault("_original_mixed", slab_model.add_mixed_slab)   # never wrap a wrapper
    def wider(body, dims, *args, **kwargs):
        kwargs["oversize"] = width_mm / 1000                    # slab width minus cavity width; 0 = exact
        return original(body, dims, *args, **kwargs)
    slab_model.add_mixed_slab = wider
    return se

def state(env, sp):
    d = env.data
    z = d.qpos[env.slab_q + 2] - env.seated_z                     # 0 = seated, ~11.6 cm = on the rails
    tilt = np.degrees(np.arcsin(np.clip(d.xmat[env.model.jnt_bodyid[0]].reshape(3, 3)[2, 1], -1, 1)))
    return f"{env.outcome():15} centre {100 * z:4.1f} cm up, tilt {tilt:+5.1f} deg"

def hands(env, sp, force):
    for u in env.hands_u:
        env.model.actuator_forcerange[u[2]] = (-force, force); env.model.actuator_forcerange[u[:2]] = (-25, 25)

def run(task):
    give, squeeze, width = task[:3]
    se = setup(give, squeeze, width, task[3] if len(task) > 3 else None)
    import slab_policy as sp
    rows = []
    for test in ("T1", "T2"):
        env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
        m, d = env.model, env.data
        m.geom_friction[env.tray_geoms, 0] = FRICTION
        hands(env, sp, 20.0)
        mujoco.mj_resetData(m, d)
        across, yaw = (0.0, 0.0) if test == "T1" else (-0.03, np.radians(3))
        d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0], sp.TARGET[1] + across, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        env._park(); mujoco.mj_step(m, d, nstep=1500)
        if test == "T1":
            rows.append(("T1 on the rails", state(env, sp))); continue
        rows.append(("T2 settled", state(env, sp)))
        y = d.qpos[env.slab_q + 1] - sp.SLAB[1] - 0.04
        done = env.sweep_both([(x, y, sp.SIDE_HEIGHT, np.pi / 2, 0.10) for x in (-0.25, 0.25)], ["move", "move"])
        rows.append(("T2 after push", state(env, sp) + f"  hands {done}"))
        for force in (20.0, 35.0):
            hands(env, sp, force)
            y = min(d.qpos[env.slab_q + 1] - sp.SLAB[1] + 0.06, sp.front_span(0.25)[1] - sp.HALF_BLOCK - 0.005)
            done = env.sweep_both([(x, y, -0.08, 0.0, 0.001) for x in (-0.25, 0.25)], ["move", "move"])
            rows.append((f"T3 press {force:.0f} N", state(env, sp) + f"  hands {done}, y {100 * (y - sp.TARGET[1]):+.0f} cm"))
    return task, rows

if __name__ == "__main__":
    tasks = [(g, k, w) for g in ("full", "half", "none") for k in (60.0, 250.0) for w in (-4, 0, 6)]
    if "--mu2" in sys.argv:                             # the calibrated slab at timber friction 2.0
        tasks = [("full", 250.0, 6, 2.0), ("full", 250.0, 10, 2.0), ("full", 250.0, 6, 5.0)]
    elif "--wide" in sys.argv:                            # stiff across, stiff edges, slab wider than the cavity
        tasks = [("full", k, w, a) for a in (2.0, 5.0) for k in (250.0, 500.0) for w in (6, 10)] + [("none", 250.0, w, 2.0) for w in (6, 10)]
    elif "--stiff" in sys.argv:                           # stiffer across: the rig slab bends less than the model
        tasks = [(g, k, w, a) for a in (0.7, 2.0, 5.0) for g in ("full", "none") for k in (60.0, 250.0) for w in (-4, 0)]
    with Pool(12, maxtasksperchild=1) as pool:          # a fresh process per setting
        for task, rows in pool.imap(run, tasks):
            g, k, w = task[:3]
            print(f"== give {g}, squeeze {k:.0f} N/m per lane, width {w:+d} mm" + (f", across stiffness x{task[3]}" if len(task) > 3 else ""))
            for label, text in rows:
                print(f"   {label:16} {text}")

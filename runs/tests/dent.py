"""How far a block hand sinks into the seated slab at 6, 10 and 20 N, against the robot's probe on the rig:
contact at the rim, stopped 0.6 cm lower at 6 N (Jakob, runs/NOTES_press_test_2026-11-28.md on press-test).
The hand starts 1 cm above the slab and is driven down for 2 s with its force capped (its 0.6 kg adds 5.9 N)."""
import numpy as np, mujoco
import slab_env as se, slab_policy as sp
for force in (0.5, 6.0, 10.0, 20.0):
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2); env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    mujoco.mj_resetData(m, d)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0], sp.TARGET[1], env.seated_z + 0.005, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=1500)
    pads = [g for g in range(m.ngeom) if m.geom(g).name.startswith("pad_surface")]
    top = max(d.geom_xpos[g, 2] + m.geom_size[g, 2] for g in pads)
    x, y = 0.25, sp.TARGET[1] - sp.SLAB[1] + 0.08
    u, q, v = env.hands_u[0], env.hands_q[0], env.hands_v[0]
    m.actuator_forcerange[u[2]] = (-force, force)
    rim = env.seated_z + sp.DEPTH / 2                    # the hand's slide joints count height from the rim
    d.qpos[q] = (x, y, top - rim + se.HAND[2] + 0.01); d.qvel[v] = 0; d.ctrl[u] = (x, y, top - rim - 0.10)
    body = m.geom_bodyid[env.hand_geoms[0]]
    lows = []
    for _ in range(200):
        mujoco.mj_step(m, d, nstep=5); lows.append(d.xpos[body, 2] - se.HAND[2])
    near = [g for g in pads if abs(d.geom_xpos[g, 0] - x) < 0.06]
    print(f"{force:4.1f} N cap (+5.9 N weight): underside {100 * (np.mean(lows[-50:]) - top):+.2f} cm vs the slab top; "
          f"nearby pad tops {100 * (max(d.geom_xpos[g, 2] + m.geom_size[g, 2] for g in near) - top):+.2f} cm; {env.outcome()}")

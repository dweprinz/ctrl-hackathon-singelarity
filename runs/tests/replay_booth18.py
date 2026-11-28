"""Recorded vs simulated slab cross-sections for the human take booth_18 (too close -> push -> press).

The recorded side reads ~/gm461_recordings/_depth/<take>/heights.npz (tools/rec_depth.py; local only,
the recordings are confidential). In booth_18 the slab lies ~15 cm too close as a straight plate tilted
~19 deg (frames 24-39), is pushed away and then sits wedged at ~14 deg, near edge up on the near rail and
far edge down at the far wall (43-47), and seats under hands pressing on top (48-53).

The sim repeats it with block hands (reach ignored: this compares physics, not the robot): settle 15 cm too
close; two hands push the near face 15 cm away; press on the near part at 20 N, then 35 N. The surface
is sampled with rays from above over the middle of the slab (|x| < 0.40 m), as the camera saw it.
Usage: python runs/tests/replay_booth18.py [--plot runs/tests/replay_booth18.png]
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slab_calib as sc                                     # noqa: E402

TAKE = "2026-11-28_17-04-33_booth_18"
PHASES = {"too close, settled": [30, 34, 38], "after the push": [43, 44, 45, 46], "pressing (mid)": [50], "seated": [57, 58, 59]}
YS = np.arange(-0.36, 0.341, 0.02)


def recorded():
    d = np.load(Path.home() / "gm461_recordings/_depth" / TAKE / "heights.npz")
    z, xs, ys, frames = d["z"], d["x"], d["y"], list(d["frames"])
    mid = np.abs(xs) < 0.40
    rim = (np.abs(np.abs(ys) - 0.284) < 0.015)
    offset = np.nanmedian(z[:, mid][:, :, rim])            # rails should read 0
    out = {}
    for phase, fs in PHASES.items():
        prof = np.nanmedian(np.stack([np.nanmedian(z[frames.index(f)][mid], axis=0) for f in fs]), axis=0) - offset
        out[phase] = np.interp(YS, ys, prof)
    return out, offset


def sim(variant):
    give, squeeze, width, across_k, mu = variant[:5]
    push = variant[5] if len(variant) > 5 else 25.0
    se = sc.setup(give, squeeze, width, across_k)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    env.reachable = lambda x, y: True                      # physics comparison: no arm limits
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = mu
    sc.hands(env, sp, 20.0)
    mujoco.mj_resetData(m, d)
    rim_z = env.seated_z + sp.DEPTH / 2
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0], sp.TARGET[1] - 0.15, env.on_rails + 0.02, 1, 0, 0, 0)
    env._park(); mujoco.mj_step(m, d, nstep=2000)
    slab_bodies = set(env.slab_bodies.tolist())

    def profile():
        mujoco.mj_forward(m, d)
        out = []
        for y in YS:
            hits = []
            for x in np.arange(-0.38, 0.381, 0.04):
                geom = np.zeros(1, np.int32)
                dist = mujoco.mj_ray(m, d, np.array([x, sp.TARGET[1] + y, rim_z + 0.6]), np.array([0, 0, -1.0]), None, 1, -1, geom)
                hits.append(rim_z + 0.6 - dist - rim_z if dist >= 0 else np.nan)
            out.append(np.nanmedian(hits))
        return np.array(out)

    result = {"too close, settled": profile()}
    near = d.qpos[env.slab_q + 1] - sp.SLAB[1]
    for u in env.hands_u:
        m.actuator_forcerange[u[:2]] = (-push, push)
    env.sweep_both([(x, near - 0.04, sp.SIDE_HEIGHT, np.pi / 2, 0.15) for x in (-0.25, 0.25)], ["move", "move"])
    result["after the push"] = profile()
    for u in env.hands_u:
        m.actuator_forcerange[u[:2]] = (-25.0, 25.0)
    for force, name in ((20.0, "press 20 N"), (35.0, "press 35 N"), (50.0, "press 50 N")):
        sc.hands(env, sp, force)
        y = d.qpos[env.slab_q + 1] - sp.SLAB[1] + 0.08
        env.sweep_both([(x, y, -0.08, 0.0, 0.001) for x in (-0.25, 0.25)], ["move", "move"])
        result[name] = profile()
    result["outcome"] = env.outcome()
    return variant, result


VARIANTS = {"old mix (x0.7, 60 N/m, -4 mm, mu 1.3)": ("full", 60.0, -4, 0.7, 1.3),
            "calibrated (x2, 250 N/m, +6 mm, mu 2.0)": ("full", 250.0, 6, 2.0, 2.0),
            "calibrated, mu 1.3": ("full", 250.0, 6, 2.0, 1.3)}

if "--best" in sys.argv:                                   # wall grip from 10 mm oversize, timber 1.3
    VARIANTS = {"calibrated +6 mm, mu 1.3": ("full", 250.0, 6, 2.0, 1.3), "+10 mm, mu 1.3": ("full", 250.0, 10, 2.0, 1.3),
                "+10 mm, squeeze 500, mu 1.3": ("full", 500.0, 10, 2.0, 1.3)}
if "--push" in sys.argv:                                   # push force per hand needed at each friction
    VARIANTS = {f"mu {mu}, push {f:.0f} N/hand": ("full", 250.0, 6, 2.0, mu, f) for mu in (1.5, 1.7, 2.0) for f in (25.0, 40.0, 60.0)}

if __name__ == "__main__":
    from multiprocessing import Pool
    rec, offset = recorded()
    with Pool(min(len(VARIANTS), 12), maxtasksperchild=1) as pool:
        sims = dict(zip(VARIANTS, [r for _, r in pool.map(sim, VARIANTS.values())]))
    print(f"recorded rails read {100 * offset:+.1f} cm before correction")
    pairs = [("too close, settled", "too close, settled"), ("after the push", "after the push"), ("seated", "press 20 N"), ("seated", "press 35 N"), ("seated", "press 50 N")]
    inside = np.abs(YS) < 0.25
    for rec_phase, sim_phase in pairs:
        print(f"\n== recorded '{rec_phase}' vs sim '{sim_phase}'   (cm above the rim; y from the near rail side)")
        print("y        " + " ".join(f"{100 * y:5.0f}" for y in YS[::2]))
        print("recorded " + " ".join("    ." if np.isnan(v) else f"{100 * v:5.1f}" for v in rec[rec_phase][::2]))
        for name, res in sims.items():
            diff = np.nanmean(np.abs(res[sim_phase][inside] - rec[rec_phase][inside]))
            print(f"{name[:8]:8} " + " ".join("    ." if np.isnan(v) else f"{100 * v:5.1f}" for v in res[sim_phase][::2]) + f"   mean gap {100 * diff:.1f} cm  ({name})")
    for name, res in sims.items():
        print(f"{name}: final outcome {res['outcome']}")
    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
        for ax, (rec_phase, sim_phase) in zip(axes, pairs[:2] + [pairs[3]]):
            ax.plot(100 * YS, 100 * rec[rec_phase], "k.-", lw=2, label=f"recorded: {rec_phase}")
            for name, res in sims.items():
                ax.plot(100 * YS, 100 * res[sim_phase], label=f"sim {name}")
            ax.axvspan(-30.9, -25.9, color="0.85"); ax.axvspan(25.9, 30.9, color="0.85")
            ax.axhline(0, color="0.6", lw=0.8); ax.axhline(-11.6, color="0.6", lw=0.8, ls=":")
            ax.set_title(f"{rec_phase} / sim: {sim_phase}"); ax.set_xlabel("across (cm), near rail left")
        axes[0].set_ylabel("slab top, cm above the rim")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(sys.argv[sys.argv.index("--plot") + 1], dpi=110)

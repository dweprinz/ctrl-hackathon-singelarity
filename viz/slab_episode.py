"""Watch slab_env.py episodes in rerun: the slab, the stand-in hand, each sweep and its result.

    python -m viz.slab_episode                         three episodes with the look-ahead planner
    python -m viz.slab_episode --episodes 5 --case diagonal --seed 3
    python -m viz.slab_episode --policy runs/slab_ppo.zip
    python -m viz.slab_episode --policy runs/slab_mjlab/two.npz --web runs/web/two-hands     browser player
    python -m viz.slab_episode --spawn                 open a viewer and watch live

The planner's trial sweeps are simulated but left out of the recording; only the sweeps it
chose appear. Drawn on top of the scene: the target cavity (green outline), where the hand may
come down from the chosen stance (faint dots), and each sweep as an arrow at the hand's height,
orange for pushing a side face and blue for pressing on top and dragging. Plots: the slab's
offset and angle relative to the cavity, the reward per sweep, and the env's error index.

Each sweep's outcome comes from slab_env (`info["outcome"]`, e.g. seated, jammed on a rail, on
top, fell). With an older slab_env that had no outcome classes, the events panel instead flags a
slab that dropped into the cavity, which that version counted as "fell".
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import rerun as rr

from viz import mjrr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--out", type=Path)
    where.add_argument("--spawn", action="store_true")
    where.add_argument("--connect", nargs="?", const="rerun+http://127.0.0.1:9876/proxy")
    where.add_argument("--web", type=Path, help="Record for the browser player (viz/web.py) into this folder")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--case", default="any", help="slab_env start case: any, diagonal, shifted, ...")
    parser.add_argument("--stance", default="front")
    parser.add_argument("--candidates", type=int, default=16, help="Planner: sweeps tried per decision")
    parser.add_argument("--policy", type=Path, help="A trained PPO policy instead of the planner")
    parser.add_argument("--filled-tray", action="store_true", help="Scenario 2: filled far tray + across-seam starts")
    parser.add_argument("--bimanual", action="store_true", help="Enable two-hand mirrored sweeps")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--contacts", action="store_true")
    parser.add_argument("--slab", default="bends", help="slab_env slab model (bends, legacy, biaxial, ...)")
    args = parser.parse_args()

    web = args.web is not None
    out = args.out
    if web:
        from viz import web as webrec
        recorder = webrec.Recorder(fps=args.fps).install()
    else:
        if not (out or args.spawn or args.connect):
            out = REPO / "runs" / "rerun" / f"slab-{datetime.now().strftime('%Y%m%d-%H%M%S')}.rrd"
            out.parent.mkdir(parents=True, exist_ok=True)
        mjrr.start(application="singelarity_slab_env", out=out, spawn=args.spawn, connect=args.connect)
        recorder = mjrr.Recorder(fps=args.fps, contacts=args.contacts).install()

    import slab_env                                                    # after install(): its mujoco calls are wrapped
    import slab_policy
    model = slab_env.load_policy(args.policy) if args.policy else None
    # what the policy was trained with, from its sizes: 5 inputs plain, 6 with the camera's confidence,
    # 12 / 13 with Derck's history; 4 outputs one hand, 5 his mirrored pair, 8 two independent hands
    inputs = slab_policy.policy_inputs(model) if model is not None else 5
    outputs = slab_policy.policy_outputs(model) if model is not None else 4
    env = slab_env.SlabEnv(args.stance, camera="confidence" if inputs in (6, 13) else "fixed", slab=args.slab,
                           hands=2 if outputs == 8 else 1, filled_tray=args.filled_tray, with_history=inputs >= 12,
                           bimanual=args.bimanual or outputs == 5)
    rim = env.rim
    if not web:
        draw_static(env, slab_env)

    successes = 0
    for number in range(args.episodes):
        seed = args.seed + number
        rng = np.random.default_rng(seed + 1000)
        obs = env.reset(seed=seed, case=args.case)
        stream = recorder.stream(env.model, env.data, **({"name": f"{args.policy.stem if args.policy else 'planner'}"}
                                                          if web else {}))
        stream.event("events", f"episode {number + 1} (seed {seed}): start {describe(env.pose())}", kind="text")
        log_pose(stream, env, 0.0)
        info, success = {}, False
        for sweep in range(1, env.horizon + 1):
            action = model.predict(obs, deterministic=True)[0] if model else look_ahead(slab_env, env, rng, args.candidates)
            started = stream.now()
            obs, reward, terminated, truncated, info = env.step(action)
            x, y, height, heading, length = info["sweep"]
            hands = info.get("sweeps") or [(x, y, height, heading, length, info["on_top"])]
            roles = info.get("roles") or ["move"]
            for hand, (hx, hy, hh, hheading, hlength, *rest) in enumerate(hands):
                role = roles[hand] if hand < len(roles) else "move"
                if role not in ("move", "hold", "push", "drag"):
                    continue
                on_top = bool(rest[0]) if rest else info["on_top"]
                colour = (240, 200, 60) if role == "hold" else ((60, 130, 230) if on_top else (240, 140, 40))
                vector = [hlength * np.cos(hheading), hlength * np.sin(hheading), 0.0]
                # on the top the hand is inside the slab: draw its arrow just above the slab
                origin = [hx, hy, rim + (max(hh, slab_env.DEPTH + 0.02) if on_top or role == "hold" else hh)]
                if web:
                    stream.event(f"sweep{sweep}", (origin, vector, "#%02x%02x%02x" % colour, f"{sweep}"), kind="arrow", t=started)
                else:
                    stream.event(f"marks/sweeps/ep{number + 1}/sweep{sweep}/hand{hand}",
                                 rr.Arrows3D(origins=[origin], vectors=[vector], colors=[colour], radii=[0.006],
                                             labels=[str(sweep)]), kind="archetype", t=started)
            stream.event("plots/reward", reward)
            log_pose(stream, env, reward)
            kind = "press on top and drag" if info["on_top"] else "push the side"
            note = f"{kind}: hand down at ({x:+.2f}, {y:+.2f}) m, {100 * height:.0f} cm above the rim, " \
                   f"{100 * length:.0f} cm towards {np.degrees(heading):+.0f} deg"
            success, outcome = verdict(info)
            stream.event("events", f"  sweep {sweep}: {note} -> {describe(env.pose())}, {outcome}"
                         + ("" if info["valid"] else " (out of reach: nothing done)"), kind="text")
            if "outcome" not in info and dropped_in(env, slab_env):       # older slab_env: no outcome classes
                stream.event("events", f"  the slab dropped into the cavity; slab_env scores this as "
                             f"{'fell' if info.get('fell') else 'not fallen'}", kind="text")
            if terminated or truncated:
                break
        successes += success
        stream.event("events", f"episode {number + 1}: {outcome} after {sweep} sweeps", kind="text")
        print(f"episode {number + 1} (seed {seed}): {outcome} after {sweep} sweeps")

    if web:
        recorder.finish(args.web, title=f"slab episodes: {args.policy.name if args.policy else 'planner'}, {args.case} starts")
    else:
        recorder.finish()
    print(f"{successes}/{args.episodes} succeeded" + (f"; recording: {out}" if out else ""))
    return 0


def verdict(info):
    """(success, outcome) from a step's info, for the slab_env of 2026-11-28 and the one before."""
    if "outcome" in info:
        return bool(info.get("success")), info["outcome"]
    return bool(info.get("aligned")), "aligned" if info.get("aligned") else ("fell" if info.get("fell") else "not aligned")


def describe(pose):
    offset, yaw = pose
    return f"{100 * offset[0]:+5.1f} cm along, {100 * offset[1]:+5.1f} cm across, turned {np.degrees(yaw):+5.1f} deg"


def look_ahead(slab_env, env, rng, candidates):
    return slab_env.look_ahead(env, rng, candidates)


def log_pose(stream, env, reward):
    offset, yaw = env.pose()
    stream.event("plots/slab/offset_along_cm", 100 * float(offset[0]))
    stream.event("plots/slab/offset_across_cm", 100 * float(offset[1]))
    stream.event("plots/slab/yaw_deg", float(np.degrees(yaw)))
    stream.event("plots/error_index", float(env.error()))


def dropped_in(env, slab_env):
    """Slab centre below the rim and over the target cavity."""
    offset, _ = env.pose()
    half = np.array([slab_env.DIMS["inner_length"], slab_env.DIMS["inner_width"]]) / 2
    return bool(env.data.xpos[env.slab][2] < env.rim - 0.03 and np.all(np.abs(offset) < half))


def draw_static(env, slab_env):
    rim = env.rim + 0.002
    cx, cy = slab_env.TARGET
    hx, hy = slab_env.DIMS["inner_length"] / 2, slab_env.DIMS["inner_width"] / 2
    outline = [[cx - hx, cy - hy, rim], [cx + hx, cy - hy, rim], [cx + hx, cy + hy, rim], [cx - hx, cy + hy, rim],
               [cx - hx, cy - hy, rim]]
    rr.log("marks/target_cavity", rr.LineStrips3D([outline], colors=[(40, 200, 90)], radii=[0.004]), static=True)
    xs, ys = np.meshgrid(np.arange(-1.0, 1.0, 0.03), np.arange(-1.0, 1.0, 0.03))
    points = [(x, y) for x, y in zip(xs.ravel(), ys.ravel()) if env.reachable(x, y)]
    if points:
        points = np.array(points)
        rr.log("marks/hand_reach", rr.Points3D(np.c_[points, np.full(len(points), rim)], colors=[(120, 200, 255, 90)],
                                               radii=[0.004]), static=True)


if __name__ == "__main__":
    sys.exit(main())

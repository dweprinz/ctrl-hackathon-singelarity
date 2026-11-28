"""Replay a press.py run log in rerun: from the robot or from simulation, after the fact.

    python -m viz.replay_press runs/20261128T101500Z-pass-robot.npz
    python -m viz.replay_press runs/<run>.npz --spawn --model-dir ../ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq

press.py saves every run as an .npz (time, phase, blend weight, force estimate, measured and
commanded joints) next to a .json of its settings and results. This draws the G1 in the
measured posture inside the trays where that run's settings put them, with the commanded
posture as a ghost (/target). The plots show the force estimate, blend weight, tracking error,
and measured against commanded angle for every waist and arm joint. Each press point appears at
the height where the hand met the slab (yellow) and where it stopped (red), as press.py
reported them.

The slab is not drawn: a robot run does not record it, and the simulated plate's angle is not
in the log either.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import rerun as rr

from viz import mjrr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="The .npz press.py wrote under runs/")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--out", type=Path, help="Recording file (default: next to the run, .rrd)")
    where.add_argument("--spawn", action="store_true")
    where.add_argument("--connect", nargs="?", const="rerun+http://127.0.0.1:9876/proxy")
    parser.add_argument("--model-dir", help="Organizers' inspire-hand-dfq directory")
    parser.add_argument("--fps", type=float, default=30)
    args = parser.parse_args()

    import g1_arms as g
    import press

    log = np.load(args.run, allow_pickle=False)
    summary_file = args.run.with_suffix(".json")
    summary = json.loads(summary_file.read_text()) if summary_file.is_file() else {"settings": {}, "results": []}
    cfg = defaults(press)
    cfg.update(summary["settings"])
    cfg = SimpleNamespace(**cfg)
    directory = g.model_directory(args.model_dir or cfg.model_dir)

    model = g.build_model(directory, press.add_scene(cfg), cfg.face)
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "slab") >= 0:
        model.geom_rgba[model.geom("slab").id, 3] = 0                  # not in the log: leave it out
    robot_only = g.build_model(directory, face=cfg.face)
    joints = [str(name) for name in log["joints"]]
    measured_at = np.array([model.joint(f"{n}_joint").qposadr[0] for n in joints])
    target_at = np.array([robot_only.joint(f"{n}_joint").qposadr[0] for n in joints])

    out = args.out
    if not (out or args.spawn or args.connect):
        out = args.run.with_suffix(".rrd")
    mjrr.start(application=f"singelarity_press_{args.run.stem}", out=out, spawn=args.spawn, connect=args.connect)
    recorder = mjrr.Recorder(fps=args.fps)
    measured, target = mujoco.MjData(model), mujoco.MjData(robot_only)
    measured.qpos[:] = model.qpos0
    target.qpos[:] = robot_only.qpos0
    scene = recorder.stream(model, measured, root="sim")
    ghost = recorder.stream(robot_only, target, root="target", alpha=0.3)

    times, labels = log["time"], log["label"]
    sides = {"left": g.SIDES["left"], "right": g.SIDES["right"], "waist": slice(0, 3)}
    last_label, next_plot = None, -1.0
    for k, t in enumerate(times):
        t = float(t)
        for data, at, key, stream, m in ((measured, measured_at, "q", scene, model),
                                         (target, target_at, "q_des", ghost, robot_only)):
            data.qpos[at] = log[key][k]
            data.time = t
            mujoco.mj_kinematics(m, data)
            stream.stepped()
        if t >= next_plot:
            next_plot = t + 0.02 - 1e-9
            q, q_des = log["q"][k], log["q_des"][k]
            scene.event("plots/blend_weight", float(log["weight"][k]), t=t)
            if np.isfinite(log["force"][k]):
                scene.event("plots/press_force_N", float(log["force"][k]), t=t)
            for name, part in sides.items():
                scene.event(f"plots/tracking_error_deg/{name}", float(np.degrees(np.abs(q_des[part] - q[part]).max())), t=t)
            for j, name in enumerate(joints):
                scene.event(f"plots/joints_deg/{name}/measured", float(np.degrees(q[j])), t=t)
                scene.event(f"plots/joints_deg/{name}/commanded", float(np.degrees(q_des[j])), t=t)
        if labels[k] != last_label:
            last_label = labels[k]
            scene.event("events", f"phase: {last_label}", kind="text", t=t)

    marks(cfg, press, summary, scene, float(times[-1]))
    if summary.get("stopped"):
        scene.event("events", f"STOPPED: {summary['stopped']}", kind="text", t=float(times[-1]))
    recorder.finish()
    print(f"{args.run.name}: {times[-1]:.1f} s, {len(summary.get('results', []))} press points"
          + (f" -> {out}" if out else ""))
    return 0


def defaults(press):
    """press.py's defaults, so logs saved by older versions still replay."""
    parsed = press.parse(["preview"])
    return dict(vars(parsed))


def marks(cfg, press, summary, scene, t_end):
    """Where each press met the slab and where it stopped, as press.py reported."""
    for r in summary.get("results", []):
        name = f"marks/press/{r['along']:+.2f}".replace("+", "p").replace("-", "m").replace(".", "_")
        text = (f"{r['along']:+.2f} m, {r['side']} arm: {r['outcome']}, met at {r.get('contact_cm')} cm, "
                f"stopped at {r.get('end_cm')} cm, peak {r.get('peak_force_n')} N")
        points, colours, labels = [], [], []
        for key, colour in (("contact_cm", (250, 210, 40)), ("end_cm", (230, 50, 40))):
            if r.get(key) is not None:
                point = press.tray_point(cfg, r["along"], cfg.inward, r[key] / 100) - [0, 0, cfg.height_offset]
                points.append(point)
                colours.append(colour)
                labels.append(f"{key.split('_')[0]} {r[key]:+.1f} cm")
        if points:
            rr.log(name, rr.Points3D(points, colors=colours, radii=[0.008], labels=labels), static=True)
        scene.event("events", text, kind="text", t=t_end)


if __name__ == "__main__":
    sys.exit(main())

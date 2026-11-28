"""Record any of the team's MuJoCo scripts into rerun, without changing the script.

    python -m viz.record -m sim.g1_pickup --headless       # Derck's scenes (run from the repo root)
    python -m viz.record -m sim.g1_transfer --headless
    python -m viz.record press.py preview
    python -m viz.record --spawn press.py preview          # open a viewer and watch it live

Recorder options come first, then the script (a .py path, or -m and a module name as with
python -m); everything after that goes to the script. The recording is written to
runs/rerun/<script>-<time>.rrd unless --out, --spawn or --connect says otherwise; open it with
`rerun <file>` (the rerun from viz/requirements.txt, so viewer and SDK versions match).

Scripts that use g1_arms.Player (press.py) also get plots: press force, blend weight, the
largest tracking error per arm, and the phase as an event. The commanded pose is drawn as a
see-through ghost under /target. That works on the robot too, because the pose comes from
rt/lowstate: `python -m viz.record --connect press.py probe --robot <interface>` shows the robot's
measured posture in a viewer you started with `rerun`. Try that against tools/fake_g1.py first;
recording adds a few milliseconds per batch to the 50 Hz loop.
"""

import argparse
import runpy
import sys
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

from viz import mjrr

REPO = Path(__file__).resolve().parent.parent


def hook_player(recorder, g1_arms, target=True):
    """Log what g1_arms.Player sends: plots, phase changes, and the pose it is aiming for."""
    Player, send, engage = g1_arms.Player, g1_arms.Player._send, g1_arms.Player.engage
    sides = {"left": g1_arms.SIDES["left"], "right": g1_arms.SIDES["right"], "waist": slice(0, 3)}

    def streams(self):
        """The measured and target scenes. Making one logs the robot's meshes, which takes most of a
        second, so it happens in engage() before the arms are taken over, not inside the loop."""
        body = self.body
        robot_data = getattr(self.robot, "data", None)
        if robot_data is not None and id(robot_data) in recorder.streams:      # simulation: already recorded
            measured = recorder.streams[id(robot_data)]
        elif robot_data is not None:
            measured = recorder.stream(self.robot.model, robot_data)
        else:                                                                # robot: pose a copy of the model
            if not hasattr(self, "_rr_measured"):
                self._rr_measured = mujoco.MjData(body.model)
            measured = recorder.stream(body.model, self._rr_measured, root="sim")
        ghost = None
        if target:
            if not hasattr(self, "_rr_target"):
                self._rr_target = mujoco.MjData(body.model)
            ghost = recorder.stream(body.model, self._rr_target, root="target", alpha=0.3)
        return measured, ghost

    def _engage(self, *args, **kwargs):
        streams(self)
        return engage(self, *args, **kwargs)

    def _send(self, q_des, gain=None, force=np.nan):
        send(self, q_des, gain, force)
        clock, label, weight, force, q, _, q_des, _ = self.records[-1]
        body = self.body
        stream, ghost = streams(self)
        if stream is None:                                  # past the scene limit: not recorded
            return
        if hasattr(self, "_rr_measured") and stream.data is self._rr_measured:  # robot: pose from the state
            stream.data.qpos[body.qadr] = q
            stream.data.time = clock
            mujoco.mj_kinematics(body.model, stream.data)
            stream.stepped()
        t = stream.now()
        if ghost is not None:
            ghost.data.qpos[body.qadr] = q_des
            ghost.data.time = t
            mujoco.mj_kinematics(body.model, ghost.data)
            ghost.stepped()
        if t >= getattr(self, "_rr_next", -1.0):            # plots at 50 Hz are plenty
            self._rr_next = t + 0.02 - 1e-9
            stream.event("plots/blend_weight", float(weight), t=t)
            if np.isfinite(force):
                stream.event("plots/press_force_N", float(force), t=t)
            for name, part in sides.items():
                stream.event(f"plots/tracking_error_deg/{name}", float(np.degrees(np.abs(q_des[part] - q[part]).max())), t=t)
        if label != getattr(self, "_rr_label", None):
            self._rr_label = label
            stream.event("events", f"phase: {label}", kind="text", t=t)

    Player._send = _send
    Player.engage = _engage


def split(argv):
    """Recorder options, then the target (a script path or `-m module`), then the target's own arguments."""
    for i, arg in enumerate(argv):
        if arg == "-m" and i + 1 < len(argv):
            return argv[:i], ("module", argv[i + 1]), argv[i + 2:]
        if arg.endswith(".py") and not arg.startswith("-"):
            return argv[:i], ("script", arg), argv[i + 1:]
    raise SystemExit("usage: python -m viz.record [options] (SCRIPT.py | -m MODULE) [ARGS...]")


def main(argv=None):
    options, (kind, target), rest = split(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     usage="python -m viz.record [options] (SCRIPT.py | -m MODULE) [ARGS...]")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--out", type=Path, help="Write the recording here (.rrd)")
    where.add_argument("--spawn", action="store_true", help="Open a rerun viewer and stream to it")
    where.add_argument("--connect", nargs="?", const="rerun+http://127.0.0.1:9876/proxy",
                       help="Stream to a running viewer (default: one started with `rerun` on this machine)")
    parser.add_argument("--fps", type=float, default=30, help="Frames per second of sim time")
    parser.add_argument("--contacts", action="store_true", help="Draw contact forces (1 cm per newton)")
    parser.add_argument("--collision", action="store_true",
                        help="Also draw collision geoms next to visual ones, and geom group 3")
    parser.add_argument("--no-target", action="store_true", help="Leave out the ghost of the commanded pose")
    parser.add_argument("--batch", type=int, default=60, help="Frames sent at once; lower for a livelier live view")
    parser.add_argument("--exact-skin", action="store_true", help="Send deformed skins per frame (large files)")
    parser.add_argument("--scenes", type=int, default=8, help="Most models recorded, side by side (default 8)")
    args = parser.parse_args(options)

    if kind == "script":
        script = Path(target).resolve()
        home, name = script.parent, script.stem
    else:
        home, name = Path.cwd(), target.rsplit(".", 1)[-1]
    out = args.out
    if not (out or args.spawn or args.connect):
        out = REPO / "runs" / "rerun" / f"{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.rrd"
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
    mjrr.start(application=f"singelarity/{name}", out=out, spawn=args.spawn, connect=args.connect)
    groups = (0, 1, 2, 3) if args.collision else (0, 1, 2)
    recorder = mjrr.Recorder(fps=args.fps, groups=groups, contacts=args.contacts, batch=args.batch,
                             skin="exact" if args.exact_skin else "rigid", collision=args.collision,
                             scenes=args.scenes).install()

    sys.path.insert(0, str(home))
    if (home / "g1_arms.py").is_file() and name != "g1_arms":
        import g1_arms
        hook_player(recorder, g1_arms, target=not args.no_target)

    code = 0
    try:
        if kind == "script":
            sys.argv = [str(script), *rest]
            runpy.run_path(str(script), run_name="__main__")
        else:
            sys.argv = [target, *rest]
            runpy.run_module(target, run_name="__main__", alter_sys=True)
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
    finally:
        recorder.finish()
        scenes = ", ".join(f"{s.scene.root} ({s.latest:.1f} s, {s.episode + 1} episode{'s' * bool(s.episode)})"
                           for s in recorder.streams.values()) or "nothing was stepped"
        print(f"\nrerun: recorded {scenes}" + (f" -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out}" if out else ""))
    return code


if __name__ == "__main__":
    sys.exit(main())

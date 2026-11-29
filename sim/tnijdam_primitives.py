"""tnijdam primitives: the G1 standing at the tray with the slab on top, ready for one primitive at a time.

Same scene as sim/level_b_eval.py (PD-controlled G1 + Inspire hands, measured trays, deformable
slab) and the same planner/executor that drives the real robot (press.plan_sweep / run_sweep /
run_pass). No policy: you call the primitives yourself, from the CLI or from Python.

    # one push, headless, prints slab pose before/after
    .venv/bin/python -m sim.tnijdam_primitives --along-cm 0 --across-cm -8 --yaw-deg 0 \
        push --x 0.2 --y -0.72 --height 0.0 --heading-deg 90 --length 0.12

    # watch it (macOS needs mjpython for the window)
    .venv/bin/mjpython -m sim.tnijdam_primitives --viewer push --x 0.2 --y -0.72 --height 0.0

    # from Python / a notebook / an agent harness
    from sim.tnijdam_primitives import TnijdamPrimitives
    sb = TnijdamPrimitives(along_cm=0, across_cm=-8, yaw_deg=3)
    sb.pose()                                   # {'along_cm':..,'across_cm':..,'yaw_deg':..,'height_cm':..,'max_edge_cm':..}
    sb.push(x=0.2, y=-0.72, heading_deg=90, length=0.12, height=0.0)
    sb.press()                                  # finishing press pass along the near edge
    sb.snapshot("runs/tnijdam_primitives.png")

Frames (all from slab_env / press.py):
  slab pose: along = along the tray's long side (robot's left is negative x of the block frame),
             across = towards (-) / away from (+) the robot, relative to the target tray's centre.
  push (x, y): where the wrist comes down, in slab_env's tray-block frame; the target tray's outer
             (near) rail is at y = -0.64, heading 90 deg = straight away from the robot.
  height:    wrist underside above the rim; 0.03 = beside the slab (a push), lower/on top = a drag.
"""

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import g1_arms as g  # noqa: E402
import press  # noqa: E402
from sim.level_b_eval import DEFAULT_FRICTION, add_level_b_scene  # noqa: E402
from sim.panel_scene import ASSETS  # noqa: E402

ORGANIZER_MODEL = REPO.parent / "ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq"


class TnijdamPrimitives:
    def __init__(self, along_cm=0.0, across_cm=-8.0, yaw_deg=0.0, *, slab_model="mix", friction=DEFAULT_FRICTION,
                 face="palm", sim_fingers=0.35, model_dir=None, viewer=False, seed=0,
                 extra_args=(), scene_extra=None):
        model_dir = model_dir or (str(ORGANIZER_MODEL) if ORGANIZER_MODEL.is_dir() else None)
        argv = ["sweep", "--face", face, "--fingers-up-deg", "-15", "5", "--sim-fingers", str(sim_fingers)]
        if model_dir:
            argv += ["--model-dir", model_dir]
        argv += list(extra_args)  # e.g. ["--lean-deg", "20", "--standoff", "0.15"]
        self.cfg = cfg = press.parse(argv)
        directory = g.model_directory(cfg.model_dir)
        self.wrist = g.Body(directory, cfg.face)
        self.hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
        self.checker = press.Checker(press.TrayScene(directory, cfg), cfg)
        self.layout = press.plan(self.wrist, self.checker, cfg)
        if self.layout is None:
            raise RuntimeError("no collision-free transit to the waiting pose")

        base_scene = add_level_b_scene(cfg, slab_model=slab_model, friction=friction)

        def scene(root):                       # scene_extra(root, cfg): add test objects (e.g. a plank)
            base_scene(root)
            if scene_extra is not None:
                scene_extra(root, cfg)
        self.robot = g.SimRobot(directory, scene,
                                viewer=viewer, fingers=cfg.sim_fingers, face=cfg.face)
        m, d = self.robot.model, self.robot.data
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC   # same contact model as benchmarks/runner.py
        m.opt.impratio = 10.0
        self.dims = json.loads((ASSETS / "dimensions.json").read_text())
        yaw = np.radians(cfg.yaw_deg)
        c, s = np.cos(yaw), np.sin(yaw)
        self.tray_rotation = np.array([[c, -s], [s, c]])
        self.tray_centre = np.array([cfg.standoff, cfg.shift]) + self.tray_rotation[:, 0] * self.dims["outer_width"] / 2
        self.slab_id = m.body("slab").id
        self.slab_q = m.joint("slab_free").qposadr[0]
        self.base_geoms = [i for i in range(m.ngeom)
                           if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("base_")]
        self.rng = np.random.default_rng(seed)
        self.reset_slab(along_cm, across_cm, yaw_deg)

        self.player = g.Player(self.robot, self.wrist, speed=cfg.speed)
        self.player.engage()
        self.player.move(self.layout["transit"], label="transit")   # arms to the waiting pose above the tray
        self.log = []

    # ---- state -------------------------------------------------------------------------------
    def reset_slab(self, along_cm, across_cm, yaw_deg, settle_steps=250):
        """Put the slab on top of the tray at this offset and let it settle."""
        d = self.robot.data
        yaw = np.pi / 2 + np.radians(self.cfg.yaw_deg + yaw_deg)
        xy = self.tray_centre + self.tray_rotation @ np.array([across_cm / 100.0, -along_cm / 100.0])
        d.qpos[self.slab_q:self.slab_q + 7] = (*xy, self.cfg.rim_height + self.dims["cavity_depth"] / 2 + 0.01,
                                               np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        d.qvel[self.robot.model.joint("slab_free").dofadr[0]:][:6] = 0
        mujoco.mj_forward(self.robot.model, d)
        for _ in range(settle_steps):
            mujoco.mj_step(self.robot.model, d)

    def pose(self):
        """Slab pose relative to the target tray, plus how far it sits above seated."""
        d = self.robot.data
        pos = (d.xpos[self.slab_id][:2] - self.tray_centre) @ self.tray_rotation
        rot = d.xmat[self.slab_id].reshape(3, 3)
        yaw = (np.arctan2(rot[1, 0], rot[0, 0]) - np.radians(self.cfg.yaw_deg) - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
        seated_z = self.cfg.rim_height - self.dims["cavity_depth"] / 2
        floor_z = self.cfg.rim_height - self.dims["cavity_depth"]
        top = -np.inf
        for gid in self.base_geoms:
            h = self.robot.model.geom_size[gid]
            corners = np.array([[sx * h[0], sy * h[1], -h[2]] for sx in (-1, 1) for sy in (-1, 1)])
            top = max(top, float((d.geom_xpos[gid][2] + corners @ d.geom_xmat[gid].reshape(3, 3)[2]).max()))
        return {"along_cm": round(float(-pos[1]) * 100, 2), "across_cm": round(float(pos[0]) * 100, 2),
                "yaw_deg": round(float(np.degrees(yaw)), 2),
                "height_cm": round((float(d.xpos[self.slab_id][2]) - seated_z) * 100, 2),
                "max_edge_cm": round((top - floor_z) * 100, 2) if self.base_geoms else None}

    # ---- benchmark metric (same as benchmarks/runner.py: measure_max_edge_cm + pass rule) --------
    def bench_metrics(self, pass_cm=2.5):
        """max/min edge height of the 13 slab sections' long edges above seated, and Derck's pass rule."""
        m, d = self.robot.model, self.robot.data
        if not hasattr(self, "_edge_reader"):
            every = {m.body(b).name for b in range(m.nbody)}
            half_w = (self.dims["inner_width"] - 0.004)
            reader = None
            for pattern in ("section_{}_{}", "section_{}_side{}"):
                pairs = [(pattern.format(i, 0), pattern.format(i, 2)) for i in range(13)]
                if all(a in every and b in every for a, b in pairs):
                    reader = ("split", [(m.body(a).id, m.body(b).id) for a, b in pairs], half_w / 6.0)
                    break
            if reader is None:
                names = ["slab" if i == 6 and f"section_{i}" not in every else f"section_{i}" for i in range(13)]
                reader = ("single", [m.body(n).id for n in names], half_w / 2.0)
            self._edge_reader = reader
        mode, items, hw = self._edge_reader
        zs = []
        for it in items:
            b0, b2 = it if mode == "split" else (it, it)
            zs.append(float((d.xpos[b0] - hw * d.xmat[b0].reshape(3, 3)[:, 1])[2]))
            zs.append(float((d.xpos[b2] + hw * d.xmat[b2].reshape(3, 3)[:, 1])[2]))
        seated_z = self.cfg.rim_height - self.dims["cavity_depth"] / 2.0
        mx, mn = (max(zs) - seated_z) * 100, (min(zs) - seated_z) * 100
        p = self.pose()
        in_xy = abs(p["along_cm"]) < 25 and abs(p["across_cm"]) < 25
        prof = [round((z - seated_z) * 100, 1) for z in zs]   # per section: near edge, far edge, ...
        return {"max_edge_cm": round(mx, 2), "min_edge_cm": round(mn, 2), "near": prof[0::2], "far": prof[1::2],
                "passed": bool(in_xy and -5.0 <= mx <= pass_cm and mn > -10.0)}

    def slab_top_at(self, x, y):
        """Height of the slab's top surface above the rim at harness point (x, y), or None if no slab there."""
        m, d = self.robot.model, self.robot.data
        along, inward = -x, y + press.BLOCK_HALF_WIDTH - press.TRAY["rim_width"]
        p = press.tray_point(self.cfg, along, inward, 0.30)
        geom = np.array([-1], dtype=np.int32)
        body_of = m.geom_bodyid
        slab_bodies = {self.slab_id} | {b for b in range(m.nbody) if (m.body(b).name or "").startswith("section_")}
        # cast from above, skipping robot geoms: step down until we hit a slab body
        start = p.copy()
        for _ in range(6):
            dist = mujoco.mj_ray(m, d, start, np.array([0, 0, -1.0]), None, 1, -1, geom)
            if dist < 0:
                return None
            hit = start[2] - dist
            if body_of[geom[0]] in slab_bodies:
                return round(hit - (self.cfg.rim_height + self.cfg.height_offset), 4)
            start = np.array([p[0], p[1], hit - 1e-3])
        return None

    # ---- primitives --------------------------------------------------------------------------
    def push(self, x, y, heading_deg=90.0, length=0.10, height=0.03, bimanual=False):
        """One sweep: wrist down at (x, y), then `length` metres along `heading_deg`. Returns a result dict."""
        before = self.pose()
        sweep = (x, y, height, np.radians(heading_deg), length)
        try:
            planner = press.plan_bimanual_sweep if bimanual else press.plan_sweep
            res = press.run_sweep(self.player, self.hand, self.cfg, planner(self.hand, self.checker, self.cfg,
                                                                               self.layout, sweep, self.rng))
        except g.Abort as exc:
            res = {"aborted": str(exc)}
            self._recover()
        out = {"primitive": "push", "args": dict(x=x, y=y, heading_deg=heading_deg, length=length, height=height,
                                                 bimanual=bimanual), "before": before, "after": self.pose(), **res}
        self.log.append(out)
        return out

    def press(self, force=20.0):
        """Finishing press pass along the near edge (the routine Jakob ran on the robot)."""
        before = self.pose()
        try:
            res = {"points": press.run_pass(self.player, self.wrist, self.cfg,
                                            {**self.layout, "transit": [self.layout["transit"][-1]]},
                                            pause=lambda _: None, limit=force, hold=self.cfg.hold)}
        except g.Abort as exc:
            res = {"aborted": str(exc)}
            self._recover()
        out = {"primitive": "press", "args": {"force": force}, "before": before, "after": self.pose(), **res}
        self.log.append(out)
        return out

    def _recover(self):
        try:
            self.player.target = self.robot.state()[0].copy()
            self.player.move([self.layout["transit"][-1]], label="recover")
        except g.Abort:
            pass

    # ---- output ------------------------------------------------------------------------------
    def snapshot(self, path, width=960, height=720, distance=2.6, azimuth=200, elevation=-35):
        """Offscreen render of the current state (no window needed)."""
        from PIL import Image
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (*self.tray_centre, self.cfg.rim_height)
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        vis = self.robot.model.vis.global_
        vis.offwidth, vis.offheight = max(vis.offwidth, width), max(vis.offheight, height)
        with mujoco.Renderer(self.robot.model, height, width) as r:
            r.update_scene(self.robot.data, cam)
            if isinstance(path, (str, Path)):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(r.render()).save(path, format="PNG")  # path or file-like
        return path

    # ---- video ---------------------------------------------------------------------------------
    def start_video(self, path, fps=25, width=960, height=540, distance=2.3, azimuth=200, elevation=-32, lookat=None):
        """Record every control tick (sim time) to an mp4 via ffmpeg; caption = current primitive."""
        import subprocess
        from PIL import Image, ImageDraw
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        vis = self.robot.model.vis.global_
        vis.offwidth, vis.offheight = max(vis.offwidth, width), max(vis.offheight, height)
        self._renderer = mujoco.Renderer(self.robot.model, height, width)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat if lookat is not None else (*self.tray_centre, self.cfg.rim_height)
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        self._cam, self.caption = cam, ""
        self._ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart",
             str(path)], stdin=subprocess.PIPE)
        every = max(1, round(1.0 / (fps * self.robot.dt))) if getattr(self.robot, "dt", None) else 2
        tick, n = self.robot.tick, [0]

        def recording_tick():
            tick()
            n[0] += 1
            if n[0] % every:
                return
            self._renderer.update_scene(self.robot.data, self._cam)
            img = Image.fromarray(self._renderer.render())
            if self.caption:
                dr = ImageDraw.Draw(img)
                dr.rectangle([12, 12, 24 + 11 * len(self.caption), 44], fill=(0, 0, 0))
                dr.text((20, 20), self.caption, fill=(255, 255, 255))
            self._ffmpeg.stdin.write(img.tobytes())
        self.robot.tick = recording_tick
        self._video_path = path
        return path

    def stop_video(self):
        if getattr(self, "_ffmpeg", None):
            self._ffmpeg.stdin.close()
            self._ffmpeg.wait()
            self._ffmpeg = None
            self._renderer.close()
        return getattr(self, "_video_path", None)

    def close(self):
        self.stop_video()
        self.player.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--along-cm", type=float, default=0.0)
    ap.add_argument("--across-cm", type=float, default=-8.0, help="negative = towards the robot (near edge on the rim)")
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--slab-model", default="mix")
    ap.add_argument("--face", choices=("palm", "back"), default="palm")
    ap.add_argument("--viewer", action="store_true", help="open a MuJoCo window (macOS: run with mjpython)")
    ap.add_argument("--snapshot", type=Path, default=REPO / "runs/tnijdam_primitives")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("push")
    p.add_argument("--x", type=float, default=0.2, help="|x| >= 0.1: the area in front of the pelvis is out of reach")
    p.add_argument("--y", type=float, default=-0.72)
    p.add_argument("--heading-deg", type=float, default=90.0)
    p.add_argument("--length", type=float, default=0.10)
    p.add_argument("--height", type=float, default=0.03)
    p.add_argument("--bimanual", action="store_true")
    q = sub.add_parser("press")
    q.add_argument("--force", type=float, default=20.0)
    a = ap.parse_args()

    sb = TnijdamPrimitives(a.along_cm, a.across_cm, a.yaw_deg, slab_model=a.slab_model, face=a.face, viewer=a.viewer)
    print("start:", sb.pose(), flush=True)
    sb.snapshot(a.snapshot / "before.png")
    if a.cmd == "push":
        r = sb.push(a.x, a.y, a.heading_deg, a.length, a.height, a.bimanual)
    elif a.cmd == "press":
        r = sb.press(a.force)
    else:
        r = None
    if r:
        print(json.dumps({k: v for k, v in r.items() if k != "points"}, indent=1, default=str))
    sb.snapshot(a.snapshot / "after.png")
    print(f"snapshots: {a.snapshot}/before.png, after.png")
    if a.viewer and sb.robot.viewer is not None:
        input("viewer open: press Enter to quit ")
    sb.close()


if __name__ == "__main__":
    main()

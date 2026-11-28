"""MuJoCo to a browser player: record body poses, play them back with three.js.

A lighter alternative to rerun for watching simulations: the recording is a folder with the
geometry once (meshes simplified as in viz.mjrr; skins as vertices weighted on their bones, which
the player blends every frame exactly as MuJoCo does) and then, per frame, the pose of every
moving body. The player (viz/web_player.html, copied into the
folder) draws it with three.js and plays it smoothly however many bodies there are.

    python -m viz.web record press.py preview                   any script, as viz.record does
    python -m viz.web record -m sim.g1_pickup --headless
    python -m viz.web serve runs/web/<name>                     open it in the browser

In your own code, as with viz.mjrr:

    from viz import web
    recorder = web.Recorder().install()      # every mujoco.mj_step from now on is recorded
    ...
    stream = recorder.stream(model, data, name="pull, bending slab")
    stream.event("text", "slid 5 cm at 16 N")              # in the events list, at sim time
    stream.event("plot/pull_N", 12.5)                      # a plotted value
    stream.event("arrow", ((x, y, z), (dx, dy, dz), "#f80", "1"), kind="arrow")
    recorder.finish("runs/web/pull-test")

Everything stays local: the files are served from this machine only (the scenes contain the
organizers' robot and tray models).
"""

import argparse
import http.server
import json
import runpy
import shutil
import socketserver
import sys
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PLAYER = Path(__file__).resolve().parent / "web_player.html"
# MuJoCo (and viz.mjrr, which needs rerun) are imported only for recording: serving needs neither.
mujoco = None


def _load():
    global mujoco, DEFAULT_RGBA, GEOM, Skin, _simplify, KINDS
    if mujoco is None:
        import mujoco as mj
        from viz.mjrr import DEFAULT_RGBA, GEOM, Skin, _simplify    # noqa: F811
        mujoco = mj
        KINDS = {GEOM.mjGEOM_PLANE: "plane", GEOM.mjGEOM_BOX: "box", GEOM.mjGEOM_SPHERE: "sphere",
                 GEOM.mjGEOM_ELLIPSOID: "ellipsoid", GEOM.mjGEOM_CAPSULE: "capsule",
                 GEOM.mjGEOM_CYLINDER: "cylinder", GEOM.mjGEOM_MESH: "mesh"}


class Scene:
    """One model: what to draw (geoms on bodies) and, per frame, where the moving bodies are."""

    def __init__(self, recorder, model, data, name, groups=(0, 1, 2), collision=False, alpha=1.0, cell=0.002):
        self.model, self.data, self.name, self.alpha = model, data, name, alpha
        self.geoms, self.times, self.frames, self.events = [], [], [], []
        collides = lambda g: model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0
        dressed = {int(model.geom_bodyid[g]) for g in range(model.ngeom) if not collides(g)}
        colour = lambda g: model.mat_rgba[model.geom_matid[g]] if (
            model.geom_matid[g] >= 0 and np.allclose(model.geom_rgba[g], DEFAULT_RGBA)) else model.geom_rgba[g]
        shown = [g for g in range(model.ngeom) if model.geom_group[g] in groups and colour(g)[3] > 0
                 and model.geom_type[g] in KINDS
                 and (collision or not collides(g) or model.geom_bodyid[g] not in dressed)]
        for g in shown:
            entry = {"body": int(model.geom_bodyid[g]), "type": KINDS[model.geom_type[g]],
                     "size": model.geom_size[g].round(5).tolist(), "pos": model.geom_pos[g].round(5).tolist(),
                     "quat": model.geom_quat[g].round(6).tolist(),
                     "rgba": [round(float(c), 3) for c in colour(g)[:3]] + [round(float(colour(g)[3]) * alpha, 3)]}
            if model.geom_type[g] == GEOM.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                faces = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
                vertices, faces = _simplify(model.mesh_vert[start:start + count].astype(float), faces, cell)
                entry["mesh"] = recorder.add_mesh(("mesh", id(model), int(mesh), cell), vertices, faces)
            self.geoms.append(entry)
        self.skins = []                                         # blended in the player from the bones' poses
        for s in range(model.nskin):
            skin = Skin(model, s)
            rgba = [round(float(c), 3) for c in skin.rgba[:3]] + [round(float(skin.rgba[3]) * alpha, 3)]
            self.skins.append(recorder.add_skin(skin, rgba))
        bodies = sorted({geom["body"] for geom in self.geoms} | {b for s in self.skins for b in s["bodies"]})
        moves = lambda b: model.body_weldid[b] != 0 or model.body_mocapid[b] >= 0
        self.moving = [b for b in bodies if b != 0 and moves(b)]
        mujoco.mj_kinematics(model, data)
        self.fixed = {b: data.xpos[b].round(5).tolist() + data.xquat[b].round(6).tolist() for b in bodies if b not in self.moving}

    def capture(self, t):
        d = self.data
        self.times.append(t)
        self.frames.append(np.concatenate([d.xpos[self.moving], d.xquat[self.moving]], 1).astype(np.float32))

    def save(self, folder, index):
        frames = np.stack(self.frames) if self.frames else np.zeros((0, len(self.moving), 7), np.float32)
        frames.astype(np.float32).tofile(folder / f"frames{index}.bin")
        np.asarray(self.times, np.float32).tofile(folder / f"times{index}.bin")
        names = {b: mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
                 for b in set(self.moving) | set(self.fixed)}
        return {"name": self.name, "geoms": self.geoms, "skins": self.skins, "moving": self.moving, "fixed": {str(b): p for b, p in self.fixed.items()},
                "bodies": {str(b): n for b, n in names.items()}, "frames": len(self.frames),
                "frames_file": f"frames{index}.bin", "times_file": f"times{index}.bin", "events": self.events}


class Stream:
    """One MjData being recorded; same timeline rules as viz.mjrr.Stream (episodes, planner trials)."""

    def __init__(self, recorder, model, data, name, alpha=1.0):
        self.recorder, self.model, self.data = recorder, model, data
        self.scene = Scene(recorder, model, data, name, recorder.groups, recorder.collision, alpha)
        self.period = 1.0 / recorder.fps
        self.offset = self.latest = 0.0
        self.last_frame = -np.inf
        self.episode = 0
        self.snapshot = None              # (data.time, sim_time, frames, events) at the last mj_getState

    def now(self):
        return self.offset + self.data.time

    def stepped(self):
        t = self.now()
        if t < self.latest - 1e-9:
            self.offset = self.latest + self.period - self.data.time
            t = self.now()
        self.latest = t
        if t >= self.last_frame + self.period - 1e-9:
            self.scene.capture(t)
            self.last_frame = t

    def reset(self):
        self.episode += 1
        self.offset = self.latest + self.period - self.data.time
        self.snapshot = None
        self.event("text", f"episode {self.episode}")

    def saved(self):
        self.snapshot = (float(self.data.time), self.now(), len(self.scene.frames), len(self.scene.events))

    def restored(self):
        """Back to the last saved state: drop what the trial recorded."""
        if self.snapshot and abs(self.data.time - self.snapshot[0]) < 1e-12:
            _, cut, frames, events = self.snapshot
            del self.scene.frames[frames:], self.scene.times[frames:], self.scene.events[events:]
            self.latest = cut
            self.last_frame = self.scene.times[-1] if self.scene.times else cut
        else:
            self.reset()

    def event(self, path, value, kind=None, t=None):
        """`path` "text" (or kind="text") for the events list; any other path with a number is a
        plotted series; kind="arrow" takes (origin, vector, colour, label)."""
        t = self.now() if t is None else t
        if kind == "arrow":
            origin, vector, colour, label = value
            entry = {"t": t, "kind": "arrow", "path": path, "origin": [float(v) for v in origin],
                     "vector": [float(v) for v in vector], "colour": colour, "label": str(label)}
        elif kind == "text" or path in ("text", "events") or isinstance(value, str):
            entry = {"t": t, "kind": "text", "text": str(value)}
        else:
            entry = {"t": t, "kind": "value", "path": path, "value": float(value)}
        self.scene.events.append(entry)


class Recorder:
    """Records every MjData that gets stepped while installed (as viz.mjrr.Recorder)."""

    def __init__(self, fps=30, groups=(0, 1, 2), collision=False, scenes=12):
        _load()
        self.fps, self.groups, self.collision, self.scenes = fps, tuple(groups), collision, scenes
        self.streams, self.skipped, self._real = {}, set(), {}
        self.meshes, self.mesh_keys = [], {}
        self.influences = {"ids": [], "weights": [], "local": []}   # skin vertices per bone, all skins
        self.skin_faces, self.skin_face_count, self.influence_count = [], 0, 0

    def add_mesh(self, key, vertices, faces):
        if key is not None and key in self.mesh_keys:
            return self.mesh_keys[key]
        self.meshes.append((np.asarray(vertices, np.float32), np.asarray(faces, np.uint32)))
        if key is not None:
            self.mesh_keys[key] = len(self.meshes) - 1
        return len(self.meshes) - 1

    def add_skin(self, skin, rgba):
        """A skin's faces and, per bone, its vertices' weights and positions in the bone's frame."""
        bones = []
        for body, ids, weights, local in skin.bones:
            bones.append({"body": body, "start": self.influence_count, "count": len(ids)})
            self.influences["ids"].append(np.asarray(ids, np.uint32))
            self.influences["weights"].append(np.asarray(weights, np.float32).ravel())
            self.influences["local"].append(np.asarray(local, np.float32).ravel())
            self.influence_count += len(ids)
        faces = np.asarray(skin.faces, np.uint32).ravel()
        entry = {"vertices": int(skin.count), "face_start": self.skin_face_count, "face_count": len(faces) // 3,
                 "bones": bones, "bodies": sorted({b["body"] for b in bones}), "rgba": rgba}
        self.skin_faces.append(faces)
        self.skin_face_count += len(faces) // 3
        return entry

    def stream(self, model, data, name=None, alpha=1.0):
        key = id(data)
        if key in self.streams and name:                          # named after it was first stepped
            self.streams[key].scene.name = name
        if key not in self.streams:
            if len(self.streams) >= self.scenes:
                self.skipped.add(key)
                return None
            self.streams[key] = Stream(self, model, data, name or f"scene {len(self.streams) + 1}", alpha)
        return self.streams[key]

    def install(self):
        real = self._real = {name: getattr(mujoco, name) for name in
                             ("mj_step", "mj_resetData", "mj_resetDataKeyframe", "mj_getState", "mj_setState")}
        recorder = self

        def mj_step(m, d, nstep=1):
            stream = None if id(d) in recorder.skipped else recorder.stream(m, d)
            if stream is None:
                return real["mj_step"](m, d, nstep)
            left = int(nstep)
            while left > 0:
                due = stream.last_frame + stream.period - stream.now()
                chunk = int(min(left, max(1, np.ceil(due / m.opt.timestep - 1e-9))))
                real["mj_step"](m, d, chunk)
                left -= chunk
                stream.stepped()

        def hook(name, method, condition=lambda *a: True):
            def wrapped(m, d, *rest):
                real[name](m, d, *rest)
                if id(d) in recorder.streams and condition(*rest):
                    getattr(recorder.streams[id(d)], method)()
            return wrapped

        mujoco.mj_step = mj_step
        mujoco.mj_resetData = hook("mj_resetData", "reset")
        mujoco.mj_resetDataKeyframe = hook("mj_resetDataKeyframe", "reset")
        mujoco.mj_getState = hook("mj_getState", "saved")
        mujoco.mj_setState = hook("mj_setState", "restored",
                                  lambda state, spec: int(spec) & int(mujoco.mjtState.mjSTATE_TIME))
        return self

    def uninstall(self):
        for name, function in self._real.items():
            setattr(mujoco, name, function)
        self._real = {}

    def finish(self, folder, title=None, layout="row", spacing=2.2):
        """Write the recording into `folder` (with the player). layout "row": scenes side by side
        along y, spacing apart; "grid": in rows of up to 3; "overlay": all in the same place."""
        self.uninstall()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        offsets = []
        for i in range(len(self.streams)):
            if layout == "overlay":
                offsets.append([0, 0, 0])
            elif layout == "grid":
                offsets.append([-(i // 3) * spacing, (i % 3) * spacing, 0])
            else:
                offsets.append([0, i * spacing, 0])
        scenes = []
        for i, stream in enumerate(self.streams.values()):
            entry = stream.scene.save(folder, i)
            entry["offset"] = offsets[i]
            scenes.append(entry)
        vertices = np.concatenate([v.ravel() for v, _ in self.meshes]) if self.meshes else np.zeros(0, np.float32)
        faces = np.concatenate([f.ravel() for _, f in self.meshes]) if self.meshes else np.zeros(0, np.uint32)
        vertices.astype(np.float32).tofile(folder / "mesh_vertices.bin")
        join = lambda parts, kind: np.concatenate(parts).astype(kind) if parts else np.zeros(0, kind)
        join(self.influences["ids"], np.uint32).tofile(folder / "skin_ids.bin")
        join(self.influences["weights"], np.float32).tofile(folder / "skin_weights.bin")
        join(self.influences["local"], np.float32).tofile(folder / "skin_local.bin")
        join(self.skin_faces, np.uint32).tofile(folder / "skin_faces.bin")
        faces.astype(np.uint32).tofile(folder / "mesh_faces.bin")
        meshes, v0, f0 = [], 0, 0
        for v, f in self.meshes:
            meshes.append({"vertex_start": v0, "vertex_count": len(v), "face_start": f0, "face_count": len(f)})
            v0, f0 = v0 + len(v), f0 + len(f)
        info = {"title": title or folder.name, "fps": self.fps, "scenes": scenes, "meshes": meshes,
                "made": datetime.now().isoformat(timespec="seconds")}
        (folder / "scene.json").write_text(json.dumps(info))
        shutil.copy(PLAYER, folder / "index.html")
        size = sum(p.stat().st_size for p in folder.iterdir()) / 1e6
        print(f"web recording: {folder} ({len(scenes)} scenes, {size:.1f} MB); view: python -m viz.web serve {folder}")
        return folder


def serve(folder, port=8765, open_browser=True):
    """Serve a recording folder on this machine only, and open it."""
    folder = Path(folder).resolve()

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(folder), **kwargs)

        def log_message(self, *args):
            pass

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), Quiet) as server:
        url = f"http://127.0.0.1:{port}/"
        print(f"serving {folder} at {url} (Ctrl-C to stop)")
        if open_browser:
            threading.Timer(0.5, webbrowser.open, (url,)).start()
        server.serve_forever()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("record", "serve"):
        print(__doc__)
        return 2
    if argv[0] == "serve":
        parser = argparse.ArgumentParser(prog="python -m viz.web serve")
        parser.add_argument("folder")
        parser.add_argument("--port", type=int, default=8765)
        parser.add_argument("--no-browser", action="store_true")
        args = parser.parse_args(argv[1:])
        serve(args.folder, args.port, not args.no_browser)
        return 0
    from viz.record import split
    options, target, rest = split(argv[1:])
    parser = argparse.ArgumentParser(prog="python -m viz.web record")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--collision", action="store_true")
    parser.add_argument("--layout", choices=("row", "grid", "overlay"), default="row")
    args = parser.parse_args(options)
    kind, target = target
    name = Path(target).stem if kind == "script" else target.rsplit(".", 1)[-1]
    out = args.out or REPO / "runs" / "web" / f"{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    recorder = Recorder(fps=args.fps, collision=args.collision).install()
    sys.path.insert(0, str(REPO))
    try:
        if kind == "module":
            sys.argv = [target, *rest]
            runpy.run_module(target, run_name="__main__", alter_sys=True)
        else:
            script = Path(target).resolve()
            sys.argv = [str(script), *rest]
            sys.path.insert(0, str(script.parent))
            runpy.run_path(str(script), run_name="__main__")
    except SystemExit:
        pass
    finally:
        recorder.finish(out, layout=args.layout)
    return 0


if __name__ == "__main__":
    sys.exit(main())

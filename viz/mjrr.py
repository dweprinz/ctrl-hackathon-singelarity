"""MuJoCo to rerun: log a model's geometry once, then body poses over time.

    recorder = Recorder(fps=30)
    recorder.install()           # from now on every mujoco.mj_step is recorded
    ...                          # run any simulation
    recorder.finish()

`install()` wraps mujoco.mj_step, mj_resetData, mj_getState and mj_setState, so scripts are
recorded without changes. Each MjData that gets stepped becomes one scene in rerun (`sim`, then
`sim2`, ...), placed 2 m apart along y so evaluations over several models read as a row of
trials; past `scenes` (default 8) further models run unrecorded. Sim time goes on one timeline, `sim_time`, that keeps running across resets, and
an `episode` timeline counts the resets.

Look-ahead planners that save the state, try something and restore it (slab_env.py does this) do
not leave their trials in the recording: frames are held back after each mj_getState and dropped
when mj_setState returns to that state.

What is drawn: geoms in the groups MuJoCo's viewer shows by default (0, 1, 2), with their
material or rgba colour, and skins (Derck's slab surface): by default cut into rigid pieces that
ride on their bones, or with skin="exact" deformed per frame the way MuJoCo deforms them.
Collision geoms are skipped on bodies that also have visual-only geoms (the organizers' G1 has a
collision copy of every mesh). Meshes are simplified by merging vertices within 2 mm (6 mm for a
ghost), which keeps a G1 recording small. Textures and height fields are left out. Optionally,
contact forces as arrows.
"""

import queue
import re
import threading

import mujoco
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

GEOM = mujoco.mjtGeom
SOLID = rr.components.FillMode.Solid
DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0])


def _part(name, fallback):
    """A name that is safe as one part of a rerun entity path."""
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name) if name else fallback


def _xyzw(wxyz):
    return np.asarray(wxyz)[..., [1, 2, 3, 0]]


def _rgba(colour, alpha=1.0):
    colour = np.clip(np.array(colour, float), 0, 1)
    colour[3] *= alpha
    return (colour * 255).round().astype(np.uint8)


def _vertex_normals(vertices, faces):
    normals = np.zeros_like(vertices)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    face_normals = np.cross(b - a, c - a)                  # length = twice the area: area-weighted
    for i in range(3):
        np.add.at(normals, faces[:, i], face_normals)
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / np.where(length > 0, length, 1)


def _simplify(vertices, faces, cell):
    """Merge vertices closer than about `cell` metres (vertex clustering) and drop collapsed faces."""
    if cell <= 0 or len(vertices) < 200:
        return vertices, faces
    _, cluster, counts = np.unique(np.floor(vertices / cell).astype(np.int64), axis=0, return_inverse=True,
                                   return_counts=True)
    cluster = cluster.reshape(-1)
    merged = np.zeros((len(counts), 3))
    np.add.at(merged, cluster, vertices)
    merged /= counts[:, None]
    faces = cluster[faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = np.unique(faces[keep], axis=0)
    return merged, faces


def _quat_matrices(wxyz):
    """Rotation matrices for an (n, 4) array of MuJoCo quaternions."""
    w, x, y, z = np.moveaxis(np.asarray(wxyz, float), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


class Skin:
    """One MuJoCo skin: vertices carried by bones (bodies), blended linearly as mjv_updateSkin does."""

    def __init__(self, model, index):
        start, count = model.skin_vertadr[index], model.skin_vertnum[index]
        self.count = count
        vertices = model.skin_vert[start:start + count].astype(float)
        self.faces = model.skin_face[model.skin_faceadr[index]:model.skin_faceadr[index] + model.skin_facenum[index]]
        self.bones, self.bind, self.rest = [], [], vertices
        for bone in range(model.skin_boneadr[index], model.skin_boneadr[index] + model.skin_bonenum[index]):
            first, n = model.skin_bonevertadr[bone], model.skin_bonevertnum[bone]
            ids = model.skin_bonevertid[first:first + n]
            weights = model.skin_bonevertweight[first:first + n]
            bind = _quat_matrices(model.skin_bonebindquat[bone])
            local = (vertices[ids] - model.skin_bonebindpos[bone]) @ bind      # bind rotation undone
            self.bind.append((model.skin_bonebindpos[bone].copy(), bind))
            self.bones.append((int(model.skin_bonebodyid[bone]), ids, weights[:, None], local))
        material = model.skin_matid[index]
        self.rgba = model.mat_rgba[material] if material >= 0 else model.skin_rgba[index]
        self.bodies = sorted({bone[0] for bone in self.bones})

    def pieces(self, overlap=0.25):
        """The skin cut into one rigid piece per bone, in that bone's frame: (body, vertices, faces).

        A face goes to every bone that carries one of its corners with at least `overlap` of the
        weight, so neighbouring pieces overlap where the skin bends instead of leaving a crack.
        Exact at the bones, a few millimetres off between them, and nothing to send per frame.
        """
        weight = np.zeros((len(self.bones), self.count))
        for j, (_, ids, weights, _) in enumerate(self.bones):
            weight[j, ids] = weights[:, 0]
        for j, (body, ids, _, _) in enumerate(self.bones):
            faces = self.faces[(weight[j][self.faces] >= overlap).any(axis=1)]
            if not len(faces):
                continue
            used, inverse = np.unique(faces, return_inverse=True)
            yield body, self.local(j, used), inverse.reshape(-1, 3)

    def local(self, j, ids):
        """Skin vertices `ids` in bone j's body frame."""
        return (self.rest[ids] - self.bind[j][0]) @ self.bind[j][1]

    def vertices(self, xpos, xquat):
        out = np.zeros((self.count, 3))
        rotations = _quat_matrices(xquat)
        for body, ids, weights, local in self.bones:
            out[ids] += weights * (xpos[body] + local @ rotations[body].T)
        return out


class Scene:
    """The static geometry of one model in rerun, and what changes per frame."""

    def __init__(self, model, data, root="sim", groups=(0, 1, 2), contacts=False, alpha=1.0, recording=None,
                 skin="rigid", skin_fps=10, collision=False, mesh_cell=None):
        self.model, self.root, self.contacts, self.rec = model, root, contacts, recording
        self.mesh_cell = (0.002 if alpha >= 1 else 0.006) if mesh_cell is None else mesh_cell   # a ghost can be coarse
        self.skin_period, self.last_skin = 1.0 / skin_fps, -np.inf   # an exact skin is big: sent less often
        self.skins = [Skin(model, s) for s in range(model.nskin)]
        self.rigid_skins, self.skin_bodies = (self.skins, []) if skin == "rigid" else ([], [])
        if skin == "rigid":
            self.skins = []
            self.skin_bodies = [b for s in self.rigid_skins for b in s.bodies]
        collides = lambda g: model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0
        dressed = {int(model.geom_bodyid[g]) for g in range(model.ngeom) if not collides(g)}
        shown = [g for g in range(model.ngeom) if model.geom_group[g] in groups and self._colour(g)[3] > 0
                 and model.geom_type[g] != GEOM.mjGEOM_HFIELD
                 and not (alpha < 1 and model.geom_type[g] == GEOM.mjGEOM_PLANE)     # a ghost needs no floor
                 # a body with visual-only geoms (the G1's meshes) also carries collision copies of them
                 and (collision or not collides(g) or model.geom_bodyid[g] not in dressed)]
        visible_bodies = ({int(model.geom_bodyid[g]) for g in shown} | {b for skin in self.skins for b in skin.bodies}
                          | set(self.skin_bodies))
        moves = lambda b: model.body_weldid[b] != 0 or model.body_mocapid[b] >= 0
        self.moving = np.array(sorted(b for b in visible_bodies if b != 0 and moves(b)), int)
        self.paths = {b: f"{root}/bodies/{_part(model.body(b).name, f'body{b}')}" for b in range(model.nbody)}
        mujoco.mj_kinematics(model, data)
        for b in sorted(visible_bodies):
            if b != 0 and not moves(b):
                self._log(self.paths[b], rr.Transform3D(translation=data.xpos[b], quaternion=_xyzw(data.xquat[b])),
                          static=True)
        for g in shown:
            self._log_geom(g, alpha)
        for i, skin in enumerate(self.skins):
            name = _part(model.skin(i).name, f"skin{i}")
            self._log(f"{root}/skins/{name}", rr.Mesh3D.from_fields(triangle_indices=skin.faces,
                                                                    albedo_factor=_rgba(skin.rgba, alpha)), static=True)
        for i, skin in enumerate(self.rigid_skins):
            name = _part(model.skin(i).name, f"skin{i}")
            for body, vertices, faces in skin.pieces():
                self._log(f"{self.paths[body]}/{name}", rr.Mesh3D(
                    vertex_positions=vertices, triangle_indices=faces, vertex_normals=_vertex_normals(vertices, faces),
                    albedo_factor=_rgba(skin.rgba, alpha)), static=True)

    def _log(self, path, archetype, static=False):
        rr.log(path, archetype, static=static, recording=self.rec)

    def _colour(self, g):
        material = self.model.geom_matid[g]
        rgba = self.model.geom_rgba[g]
        if material >= 0 and np.allclose(rgba, DEFAULT_RGBA):
            return self.model.mat_rgba[material]
        return rgba

    def _log_geom(self, g, alpha):
        model = self.model
        kind, size = model.geom_type[g], model.geom_size[g]
        path = f"{self.paths[model.geom_bodyid[g]]}/{_part(model.geom(g).name, f'geom{g}')}"
        colour = [_rgba(self._colour(g), alpha)]
        if kind == GEOM.mjGEOM_PLANE:
            half = [size[0] or 3.0, size[1] or 3.0, 0.0005]
            shape = rr.Boxes3D(half_sizes=[half], centers=[[0, 0, -0.0005]], colors=colour, fill_mode=SOLID)
        elif kind == GEOM.mjGEOM_BOX:
            shape = rr.Boxes3D(half_sizes=[size], colors=colour, fill_mode=SOLID)
        elif kind in (GEOM.mjGEOM_SPHERE, GEOM.mjGEOM_ELLIPSOID):
            half = [size[0]] * 3 if kind == GEOM.mjGEOM_SPHERE else size
            shape = rr.Ellipsoids3D(half_sizes=[half], colors=colour, fill_mode=SOLID)
        elif kind == GEOM.mjGEOM_CAPSULE:          # rerun's capsule starts at the origin and runs along +z
            shape = rr.Capsules3D(lengths=[2 * size[1]], radii=[size[0]], translations=[[0, 0, -size[1]]],
                                  colors=colour, fill_mode=SOLID)
        elif kind == GEOM.mjGEOM_CYLINDER:
            shape = rr.Cylinders3D(lengths=[2 * size[1]], radii=[size[0]], colors=colour, fill_mode=SOLID)
        elif kind == GEOM.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start:start + count].astype(float)
            faces = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
            vertices, faces = _simplify(vertices, faces, self.mesh_cell)
            shape = rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces,
                              vertex_normals=_vertex_normals(vertices, faces), albedo_factor=colour[0])
        else:
            return
        self._log(path, rr.Transform3D(translation=model.geom_pos[g], quaternion=_xyzw(model.geom_quat[g])), static=True)
        self._log(path, shape, static=True)

    # ---- per frame
    def capture(self, data, t):
        frame = {"xpos": data.xpos[self.moving].copy(), "xquat": data.xquat[self.moving].copy()}
        if self.skins and t >= self.last_skin + self.skin_period - 1e-9:
            frame["skins"] = [skin.vertices(data.xpos, data.xquat) for skin in self.skins]
            self.last_skin = t
        if self.contacts:
            origins, vectors, wrench = [], [], np.zeros(6)
            for i in range(data.ncon):
                mujoco.mj_contactForce(self.model, data, i, wrench)
                if wrench[0] > 0.1:
                    contact = data.contact[i]
                    origins.append(contact.pos.copy())
                    vectors.append(contact.frame.reshape(3, 3).T @ wrench[:3] * 0.01)   # 1 cm per newton
            frame["contacts"] = (np.array(origins).reshape(-1, 3), np.array(vectors).reshape(-1, 3))
        return frame

    def write(self, times, frames, episodes):
        if not frames:
            return
        index = [rr.TimeColumn("sim_time", duration=times), rr.TimeColumn("episode", sequence=episodes)]
        xpos = np.stack([f["xpos"] for f in frames])
        xquat = _xyzw(np.stack([f["xquat"] for f in frames]))
        for k, body in enumerate(self.moving):
            rr.send_columns(self.paths[body], indexes=index, recording=self.rec,
                            columns=rr.Transform3D.columns(translation=xpos[:, k], quaternion=xquat[:, k]))
        with_skin = [k for k, f in enumerate(frames) if "skins" in f]
        skin_index = [rr.TimeColumn("sim_time", duration=np.asarray(times)[with_skin]),
                      rr.TimeColumn("episode", sequence=np.asarray(episodes)[with_skin])]
        for i, skin in enumerate(self.skins if with_skin else []):
            vertices = np.stack([frames[k]["skins"][i] for k in with_skin])
            normals = np.stack([_vertex_normals(v, skin.faces) for v in vertices])
            rr.send_columns(f"{self.root}/skins/{_part(self.model.skin(i).name, f'skin{i}')}", indexes=skin_index,
                            recording=self.rec,
                            columns=rr.Mesh3D.columns(vertex_positions=vertices.reshape(-1, 3),
                                                      vertex_normals=normals.reshape(-1, 3)).partition([skin.count] * len(with_skin)))
        if self.contacts:
            lengths = [len(f["contacts"][0]) for f in frames]
            origins = np.concatenate([f["contacts"][0] for f in frames]).reshape(-1, 3)
            vectors = np.concatenate([f["contacts"][1] for f in frames]).reshape(-1, 3)
            rr.send_columns(f"{self.root}/contacts", indexes=index, recording=self.rec,
                            columns=rr.Arrows3D.columns(origins=origins, vectors=vectors).partition(lengths))


class Stream:
    """One MjData being recorded: its scene, its place on the timeline and its held-back frames."""

    def __init__(self, recorder, model, data, root, alpha=1.0):
        self.recorder, self.model, self.data = recorder, model, data
        self.auto = False
        self.scene = Scene(model, data, root, recorder.groups, recorder.contacts, alpha, recorder.rec, recorder.skin,
                           collision=recorder.collision)
        self.period = 1.0 / recorder.fps
        self.offset = 0.0                 # sim_time = offset + data.time
        self.latest = 0.0                 # the latest sim_time seen
        self.last_frame = -np.inf
        self.episode = 0
        self.held = []                    # (sim_time, episode, frame)
        self.events = []                  # (sim_time, episode, kind, path, value)
        self.snapshot = None              # (data.time, sim_time) at the last mj_getState

    def now(self):
        return self.offset + self.data.time

    def stepped(self):
        t = self.now()
        if t < self.latest - 1e-9:        # time went back without a reset we saw: keep the timeline running
            self.offset = self.latest + self.period - self.data.time
            t = self.now()
        self.latest = t
        if t >= self.last_frame + self.period - 1e-9:
            self.capture(t)

    def capture(self, t=None):
        t = self.now() if t is None else t
        self.held.append((t, self.episode, self.scene.capture(self.data, t)))
        self.last_frame = t
        if len(self.held) >= self.recorder.batch:
            self.commit(self.snapshot[1] if self.snapshot else np.inf)

    def reset(self):
        """mj_resetData: a new episode, later on the same timeline."""
        self.commit(self.snapshot[1] if self.snapshot else np.inf)
        self.episode += 1
        self.offset = self.latest + self.period - self.data.time
        self.snapshot = None
        self.event("events", f"episode {self.episode}", kind="text")

    def saved(self):
        """mj_getState: everything so far is real; hold back what follows."""
        self.snapshot = (float(self.data.time), self.now())
        self.commit(self.snapshot[1])

    def restored(self):
        """mj_setState: back to the last saved state drops the trial; anything else is a jump."""
        if self.snapshot and abs(self.data.time - self.snapshot[0]) < 1e-12:
            cut = self.snapshot[1]
            self.held = [h for h in self.held if h[0] <= cut + 1e-12]
            self.events = [e for e in self.events if e[0] <= cut + 1e-12]
            self.latest = cut
            self.last_frame = self.held[-1][0] if self.held else cut
            skins = [h[0] for h in self.held if "skins" in h[2]]
            self.scene.last_skin = min(self.scene.last_skin, skins[-1] if skins else cut)
        else:
            self.reset()

    def event(self, path, value, kind="scalar", t=None):
        """Log at sim time `t` (default: now), held back like frames. `kind` is "scalar", "text",
        or "archetype" for any rerun archetype passed as `value`."""
        self.events.append((self.now() if t is None else t, self.episode, kind, path, value))

    def commit(self, upto=np.inf):
        """Send everything held at or before sim time `upto` (on the recorder's writer thread)."""
        frames = [h for h in self.held if h[0] <= upto + 1e-12]
        self.held = [h for h in self.held if h[0] > upto + 1e-12]
        events = [e for e in self.events if e[0] <= upto + 1e-12]
        self.events = [e for e in self.events if e[0] > upto + 1e-12]
        if frames or events:
            self.recorder.submit(self._write, frames, events)

    def _write(self, frames, events):
        rec = self.recorder.rec
        if frames:
            self.scene.write(np.array([h[0] for h in frames]), [h[2] for h in frames], [h[1] for h in frames])
        series = {}
        for t, episode, kind, path, value in events:           # scalars go out as columns, one call per plot
            if kind == "scalar":
                series.setdefault(path, []).append((t, episode, value))
        for path, rows in series.items():
            t, episode, value = (np.array(c) for c in zip(*rows))
            rr.send_columns(path, indexes=[rr.TimeColumn("sim_time", duration=t), rr.TimeColumn("episode", sequence=episode)],
                            columns=rr.Scalars.columns(scalars=value.astype(float)), recording=rec)
        for t, episode, kind, path, value in events:
            if kind == "scalar":
                continue
            rr.set_time("sim_time", duration=t, recording=rec)
            rr.set_time("episode", sequence=episode, recording=rec)
            rr.log(path, rr.TextLog(str(value)) if kind == "text" else value, recording=rec)


class Recorder:
    """Records every MjData that gets stepped while installed. See the module docstring."""

    def __init__(self, fps=30, groups=(0, 1, 2), contacts=False, batch=60, skin="rigid", collision=False,
                 scenes=8, spacing=2.0, recording=None):
        """`skin`: "rigid" attaches skin pieces to their bones (small files), "exact" sends the
        deformed skin at 10 frames per second (about 1.5 MB per second for Derck's slab)."""
        self.fps, self.groups, self.contacts, self.batch, self.rec = fps, tuple(groups), contacts, batch, recording
        self.skin, self.collision = skin, collision
        self.scenes, self.spacing, self.skipped = scenes, spacing, set()   # several models: one row of scenes
        self.streams = {}
        self._real = {}
        self._queue = self._writer = None
        self._extra = []                  # streams not driven by mj_step (see stream())

    # ---- streams
    def stream(self, model, data, root=None, alpha=1.0):
        """The stream for `data`, made on first use, or None past the `scenes` limit. Call it yourself
        for data you pose by hand (mj_kinematics instead of mj_step), then stepped() on it."""
        key = id(data)
        if key not in self.streams:
            if root is None:
                count = sum(1 for s in self.streams.values() if s.auto)
                if count >= self.scenes:
                    self.skipped.add(key)
                    return None
                root = "sim" if count == 0 else f"sim{count + 1}"
                if count:                                    # side by side, like a grid of trials
                    rr.log(root, rr.Transform3D(translation=[0, count * self.spacing, 0]), static=True,
                           recording=self.rec)
            self.streams[key] = Stream(self, model, data, root, alpha)
            self.streams[key].auto = root.startswith("sim") and alpha >= 1
        return self.streams[key]

    def primary(self):
        return next(iter(self.streams.values()), None)

    # ---- hooks
    def install(self):
        real = self._real = {name: getattr(mujoco, name) for name in
                             ("mj_step", "mj_resetData", "mj_resetDataKeyframe", "mj_getState", "mj_setState")}
        recorder = self

        def mj_step(m, d, nstep=1):
            stream = None if id(d) in recorder.skipped else recorder.stream(m, d)
            if stream is None:
                return real["mj_step"](m, d, nstep)
            left = int(nstep)
            while left > 0:               # step in chunks that end where the next frame is due
                due = stream.last_frame + stream.period - stream.now()
                chunk = int(min(left, max(1, np.ceil(due / m.opt.timestep - 1e-9))))
                real["mj_step"](m, d, chunk)
                left -= chunk
                stream.stepped()

        def mj_resetData(m, d):
            real["mj_resetData"](m, d)
            if id(d) in recorder.streams:
                recorder.streams[id(d)].reset()

        def mj_resetDataKeyframe(m, d, key):
            real["mj_resetDataKeyframe"](m, d, key)
            if id(d) in recorder.streams:
                recorder.streams[id(d)].reset()

        def mj_getState(m, d, state, spec):
            real["mj_getState"](m, d, state, spec)
            if id(d) in recorder.streams:
                recorder.streams[id(d)].saved()

        def mj_setState(m, d, state, spec):
            real["mj_setState"](m, d, state, spec)
            if id(d) in recorder.streams and int(spec) & int(mujoco.mjtState.mjSTATE_TIME):
                recorder.streams[id(d)].restored()

        for name, function in (("mj_step", mj_step), ("mj_resetData", mj_resetData),
                               ("mj_resetDataKeyframe", mj_resetDataKeyframe),
                               ("mj_getState", mj_getState), ("mj_setState", mj_setState)):
            setattr(mujoco, name, function)
        return self

    def uninstall(self):
        for name, function in self._real.items():
            setattr(mujoco, name, function)
        self._real = {}

    # ---- writing, off the caller's thread so a control loop is not held up by serialisation
    def submit(self, function, *args):
        if self._queue is None:
            self._queue = queue.Queue()
            self._writer = threading.Thread(target=self._drain, name="rerun-writer", daemon=True)
            self._writer.start()
        self._queue.put((function, args))

    def _drain(self):
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                job[0](*job[1])
            except Exception as problem:                        # a bad frame must not end the recording
                print(f"rerun writer: {problem!r}")
            finally:
                self._queue.task_done()

    def finish(self):
        for stream in self.streams.values():
            stream.commit()
        if self._queue is not None:
            self._queue.put(None)
            self._writer.join()
            self._queue = None
        self.uninstall()


def start(application="singelarity", out=None, spawn=False, connect=None, blueprint=None):
    """Start a rerun recording: to a file, a new viewer window, or a running viewer (gRPC url)."""
    rr.init(re.sub(r"[^A-Za-z0-9_\-]", "_", application), spawn=False)
    blueprint = blueprint or default_blueprint()
    if out:
        rr.save(out, default_blueprint=blueprint)
    elif connect:
        rr.connect_grpc(connect, default_blueprint=blueprint)
    else:
        rr.spawn(default_blueprint=blueprint) if spawn else rr.save("recording.rrd", default_blueprint=blueprint)
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.set_time("sim_time", duration=0.0)


def default_blueprint():
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="Scene", origin="/", contents=["/**", "- /plots/**", "- /events/**"]),
            rrb.Vertical(rrb.TimeSeriesView(name="Plots", origin="/plots"),
                         rrb.TextLogView(name="Events", origin="/events"), row_shares=[3, 1]),
            column_shares=[3, 2]),
        collapse_panels=True)


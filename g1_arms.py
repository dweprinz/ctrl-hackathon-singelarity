"""Upper-body control for the G1: kinematics, gravity feedforward and safe trajectory playback.

One Player drives either backend through the same calls:

    SimRobot   the organizers' MuJoCo model (pelvis fixed), driven with the same joint law the
               real motors run: torque = kp (q_des - q) + kd (dq_des - dq) + feedforward
    RealRobot  the robot itself, through Unitree's rt/arm_sdk topic, which blends these commands
               with the built-in balance controller (weight 0 = built-in, 1 = ours)

Seventeen joints are commanded, in Unitree's order: waist yaw, roll, pitch, then seven joints
per arm (left, right). That is the joint set of Unitree's own g1_arm7_sdk_dds_example.py, and the
gains are the ones Unitree uses for teleoperation.

RealRobot needs unitree_sdk2py, which is not on PyPI. Use Python 3.10 (its Cyclone DDS wheel
exists for 3.10 and fails to build on 3.11) and install it from a clone in editable mode,
because a plain install from the Git URL leaves out the checksum library:

    git clone https://github.com/unitreerobotics/unitree_sdk2_python
    pip install -e unitree_sdk2_python

RealRobot follows Unitree's example line by line and has run a full press pass against a local
stand-in for the robot (tools/fake_g1.py), but never on hardware. Run Unitree's example first.
Not known and worth testing in a safe pose: what the robot does with the arms if this process
dies while the weight is 1.
"""

import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent
WAIST = ("waist_yaw", "waist_roll", "waist_pitch")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINTS = WAIST + tuple(f"left_{name}" for name in ARM) + tuple(f"right_{name}" for name in ARM)
MOTOR_INDEX = {name: 12 + i for i, name in enumerate(JOINTS)}    # slots in Unitree's LowCmd / LowState
WEIGHT_INDEX = 29                                                 # motor_cmd[29].q carries the blend weight
SIDES = {"left": slice(3, 10), "right": slice(10, 17)}
HANDS = {"left": "L_hand_base_link", "right": "R_hand_base_link"}
FINGER_MOTORS = ("thumb_proximal_yaw", "thumb_proximal_pitch", "index_proximal", "middle_proximal",
                 "ring_proximal", "pinky_proximal")

# Gains Unitree uses for teleoperation through rt/arm_sdk (xr_teleoperate, G1_29_ArmController):
# 300 / 3 for the waist, 80 / 3 for shoulders and elbows, 40 / 1.5 for the wrists.
KP = np.array([300.0] * 3 + ([80.0] * 4 + [40.0] * 3) * 2)
KD = np.array([3.0] * 3 + ([3.0] * 4 + [1.5] * 3) * 2)
# Where the arm presses: the underside of the wrist housing, just behind the hand. With the hand
# level or tipped fingers-up it is the lowest point of the arm, it is the sturdiest part, and a
# push there puts no load on the wrist motors or the fingers. Measured from the hand base: this far
# towards the fingers (negative = towards the forearm) and this far out of the mid-plane. "back"
# turns the back of the hand down, which also keeps the thumb on top; "palm" is the alternative.
CONTACT_ALONG_FINGERS = -0.02
CONTACT_TO_SURFACE = 0.030
PARK = np.array([0, 0, 0, 0.2, 0.2, 0, 1.28, 0, 0, 0, 0.2, -0.2, 0, 1.28, 0, 0, 0], float)  # arms hanging


class Abort(RuntimeError):
    """A safety check failed during playback; the Player releases the arms before re-raising."""


def model_directory(value=None):
    """The organizers' insulate-the-wall/inspire-hand-dfq folder (same lookup as reach_demo.py)."""
    if value:
        candidates = [Path(value).expanduser().resolve()]
    else:
        candidates = [parent / "ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq"
                      for parent in (REPO.parent, REPO.parent.parent)]
    for candidate in candidates:
        if (candidate / "g1_inspire_dfq.xml").is_file():
            return candidate
    raise FileNotFoundError("Robot model not found. Pass --model-dir with the organizers' "
                            "insulate-the-wall/inspire-hand-dfq directory.")


def hand_axes(model, data, side):
    """Unit axes of a hand in its own frame: (towards the fingers, out of the palm)."""
    prefix = HANDS[side][0]
    hand = model.body(HANDS[side]).id
    joint = model.joint(f"{prefix}_middle_proximal_joint")
    tip = model.body(f"{prefix}_middle_intermediate").id
    points = []
    for angle in (0.0, 0.4):                      # the fingertip moves towards the palm side as it closes
        mujoco.mj_resetData(model, data)
        data.qpos[joint.qposadr[0]] = angle
        mujoco.mj_kinematics(model, data)
        points.append(data.xmat[hand].reshape(3, 3).T @ (data.xpos[tip] - data.xpos[hand]))
    snap = lambda v: np.eye(3)[np.argmax(np.abs(v))] * np.sign(v[np.argmax(np.abs(v))])
    mujoco.mj_resetData(model, data)
    return snap(points[0]), snap(points[1] - points[0])


def build_model(directory, scene=None, face="back", along=None):
    """The organizers' robot with a contact site on each hand; `scene(root)` may add to the MJCF.

    `along` moves the site along the hand: the default is the wrist underside (CONTACT_ALONG_FINGERS),
    about 0.07 is the middle of the hand, which reaches further and suits light pushes."""
    along = CONTACT_ALONG_FINGERS if along is None else along
    root = ET.parse(Path(directory) / "g1_inspire_dfq.xml").getroot()
    root.find("compiler").set("meshdir", str(directory))
    plain = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    scratch = mujoco.MjData(plain)
    world = root.find("worldbody")
    for side, body in HANDS.items():
        fingers, palm = hand_axes(plain, scratch, side)
        point = along * fingers + CONTACT_TO_SURFACE * (palm if face == "palm" else -palm)
        hand = world.find(f".//body[@name='{body}']")
        ET.SubElement(hand, "site", name=f"{side}_contact", pos=" ".join(f"{v:.4f}" for v in point),
                      size="0.008", rgba="0.1 0.8 1 1")
    ET.SubElement(world, "light", pos="0.5 -1 3", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05", contype="0",
                  conaffinity="0", rgba="0.22 0.25 0.30 1")
    if scene:
        scene(root)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Body:
    """Kinematics and statics of the waist and arms, on a robot-only copy of the model."""

    def __init__(self, directory, face="back", along=None):
        self.directory, self.face, self.along = directory, face, CONTACT_ALONG_FINGERS if along is None else along
        self.model = build_model(directory, face=face, along=along)
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(f"{name}_joint") for name in JOINTS]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.dadr = np.array([j.dofadr[0] for j in joints])
        self.lower = np.array([j.range[0] for j in joints])
        self.upper = np.array([j.range[1] for j in joints])
        self.torque_limit = np.array([self.model.jnt_actfrcrange[j.id, 1] for j in joints])
        self.sites = {side: self.model.site(f"{side}_contact").id for side in SIDES}
        self.elbows = {side: self.model.body(f"{side}_elbow_link").id for side in SIDES}
        self.axes = {}
        for side in SIDES:                                     # (towards the fingers, out of the pressing face)
            fingers, palm = hand_axes(self.model, self.data, side)
            self.axes[side] = (fingers, palm if face == "palm" else -palm)
        self.shell = {side: self._shell(side) for side in SIDES}

    def _shell(self, side):
        """Surface points of the forearm end, wrist and hand shell, per body, in body coordinates."""
        clouds = []
        for name in (f"{side}_wrist_roll_link", f"{side}_wrist_pitch_link", f"{side}_wrist_yaw_link", HANDS[side]):
            body = self.model.body(name).id
            for geom in range(self.model.ngeom):
                if (self.model.geom_bodyid[geom] == body and self.model.geom_contype[geom]
                        and self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH):
                    mesh = self.model.geom_dataid[geom]
                    start = self.model.mesh_vertadr[mesh]
                    vertices = self.model.mesh_vert[start:start + self.model.mesh_vertnum[mesh]]
                    rotation = np.zeros(9)
                    mujoco.mju_quat2Mat(rotation, self.model.geom_quat[geom])
                    clouds.append((body, self.model.geom_pos[geom] + vertices @ rotation.reshape(3, 3).T))
        return clouds

    def lowest(self, side, q):
        """The lowest point of the forearm end, wrist and hand shell in pose `q`: what touches a
        level surface first. Returns its position."""
        self._set(q)
        best = None
        for body, cloud in self.shell[side]:
            world = self.data.xpos[body] + cloud @ self.data.xmat[body].reshape(3, 3).T
            point = world[np.argmin(world[:, 2])]
            if best is None or point[2] < best[2]:
                best = point
        return best.copy()

    def _set(self, q):
        self.data.qpos[:] = 0
        self.data.qvel[:] = 0
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def gravity(self, q):
        """Joint torques that hold pose `q` against gravity (pelvis upright)."""
        self._set(q)
        out = np.zeros(self.model.nv)
        mujoco.mj_rne(self.model, self.data, 0, out)
        return out[self.dadr]

    def contact(self, side, q):
        """The hand's pressing point: position, finger direction, outward normal of the pressing
        face, and the 3 x 17 Jacobians of position and rotation."""
        self._set(q)
        site = self.sites[side]
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site)
        rotation = self.data.xmat[self.model.site_bodyid[site]].reshape(3, 3)
        fingers, face = (rotation @ axis for axis in self.axes[side])
        return self.data.site_xpos[site].copy(), fingers, face, jacp[:, self.dadr], jacr[:, self.dadr]

    def clamp(self, q, margin=0.02):
        return np.clip(q, self.lower + margin, self.upper - margin)

    def arm_points(self, side, q):
        """Heights of the elbow, the wrist and the pressing point, for clearance checks."""
        self._set(q)
        wrist = self.model.body(f"{side}_wrist_pitch_link").id
        return (float(self.data.xpos[self.elbows[side]][2]), float(self.data.xpos[wrist][2]),
                float(self.data.site_xpos[self.sites[side]][2]))

    def solve(self, side, target, seed, fingers_up=(0.0, 0.0), bank=0.0, heading=None, waist_yaw=0.0,
              posture=None, iterations=150):
        """Damped least squares for one hand: its pressing point at `target`, pressing face down.

        fingers_up  (low, high) in radians: how far above level the fingers may point
        bank        how far the hand may bank to either side, radians
        heading     optional direction on the floor the fingers should roughly point along
        waist_yaw   if not zero, the waist may twist within +-this many radians
        posture     a pose the spare freedom is pulled towards (default: the seed)

        Moves that arm's seven joints, and the waist yaw if allowed. Returns (q, position error in
        metres, orientation violation in radians).
        """
        q = self.clamp(np.array(seed, float))
        free = np.zeros(len(JOINTS), bool)
        free[SIDES[side]] = True
        lower, upper = self.lower + 0.02, self.upper - 0.02
        if waist_yaw:
            free[0] = True
            lower[0], upper[0] = max(lower[0], -waist_yaw), min(upper[0], waist_yaw)
        columns = np.where(free)[0]
        posture = q.copy() if posture is None else np.asarray(posture, float)
        band = (np.sin(fingers_up[0]), np.sin(fingers_up[1]))
        outside = lambda value, low, high: low - value if value < low else high - value if value > high else 0.0

        def errors(q):
            point, fingers, face, jacp, jacr = self.contact(side, q)
            across = np.cross(face, fingers)                       # the hand's width direction
            tilt = [outside(fingers[2], *band), outside(across[2], -np.sin(bank), np.sin(bank))]
            rows = [(fingers[1] * jacr[0] - fingers[0] * jacr[1]) * (tilt[0] != 0),
                    (across[1] * jacr[0] - across[0] * jacr[1]) * (tilt[1] != 0)]
            error = [*(target - point), *tilt]
            if heading is not None:                                # a weak pull on where the fingers point
                turn = np.arctan2(fingers[0] * heading[1] - fingers[1] * heading[0], fingers[:2] @ heading)
                error.append(0.3 * turn)
                rows.append(0.3 * jacr[2])
            return np.array(error), np.vstack([jacp, rows])[:, columns], face

        for _ in range(iterations):
            error, jac, _ = errors(q)
            pinv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-4 * np.eye(len(error)))
            step = pinv @ error + (np.eye(len(columns)) - pinv @ jac) @ (0.2 * (posture[columns] - q[columns]))
            q[columns] = np.clip(q[columns] + np.clip(step, -0.2, 0.2), lower[columns], upper[columns])
        error, _, face = errors(q)
        upside_down = face[2] > -0.5                               # the pressing face must look at the floor
        return q, float(np.linalg.norm(error[:3])) + (1.0 if upside_down else 0.0), float(np.abs(error[3:5]).max())

    def press_force(self, side, q, torque):
        """Downward force at the pressing point that best explains the arm torques `torque` (7 values).

        The push is taken to be straight down, and only the shoulder and elbow are used: a push at
        the wrist loads those, while the wrist joints mostly reorient the hand. Solving for a force
        in all three directions instead is useless near full reach, where a force along the arm
        needs no joint torque and so cannot be told from zero.
        """
        per_newton = -self.contact(side, q)[3][2, SIDES[side]][:4]   # joint torque per newton pushed down
        return float(np.asarray(torque)[:4] @ per_newton / (per_newton @ per_newton))

    def push_force(self, side, q, torque, direction):
        """Force along the unit vector `direction` at the pressing point that best explains the arm
        torques, from the shoulder and elbow only (see press_force)."""
        per_newton = (self.contact(side, q)[3][:, SIDES[side]][:, :4]).T @ np.asarray(direction, float)
        return float(np.asarray(torque)[:4] @ per_newton / max(per_newton @ per_newton, 1e-9))

    def press_capacity(self, side, q):
        """Largest downward force in pose `q` before an arm joint reaches its torque limit."""
        per_newton = np.abs(self.contact(side, q)[3][2, SIDES[side]])  # joint torque per newton pushed down
        spare = self.torque_limit[SIDES[side]] - np.abs(self.gravity(q)[SIDES[side]])
        loaded = per_newton > 1e-6
        return float(np.min(spare[loaded] / per_newton[loaded]))


def mirrored(q):
    """The same pose with left and right arms swapped (and the waist twist reversed)."""
    flip = np.array([1, -1, -1, 1, -1, 1, -1], float)           # roll and yaw joints change sign
    out = np.array(q, float)
    out[0], out[1] = -q[0], -q[1]
    out[SIDES["left"]], out[SIDES["right"]] = flip * q[SIDES["right"]], flip * q[SIDES["left"]]
    return out


class Polyline:
    """A joint-space path through knots, parametrised by the largest joint travel in radians."""

    def __init__(self, knots):
        self.knots = np.array(knots, float)
        steps = np.abs(np.diff(self.knots, axis=0)).max(axis=1) if len(self.knots) > 1 else np.zeros(0)
        self.marks = np.concatenate([[0.0], np.cumsum(np.maximum(steps, 1e-9))])
        self.length = float(self.marks[-1])

    def at(self, travel):
        travel = float(np.clip(travel, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.marks, travel, side="right") - 1, 0, len(self.knots) - 2))
        span = self.marks[i + 1] - self.marks[i]
        return self.knots[i] + (self.knots[i + 1] - self.knots[i]) * ((travel - self.marks[i]) / span)


class SimRobot:
    """The organizers' model as a stand-in for the robot, with the motors' joint law."""

    dt = 0.02

    def __init__(self, directory, scene=None, viewer=False, fingers=0.0, face="back"):
        self.model = build_model(directory, scene, face)
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(f"{name}_joint") for name in JOINTS]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.dadr = np.array([j.dofadr[0] for j in joints])
        self.limit = np.array([self.model.jnt_actfrcrange[j.id, 1] for j in joints])
        for name in JOINTS:                                   # our law replaces these position motors
            actuator = self.model.actuator(name).id
            self.model.actuator_gainprm[actuator, 0] = 0
            self.model.actuator_biasprm[actuator, 1:3] = 0
        for prefix in "LR":
            for motor in FINGER_MOTORS[2:]:                   # 0 = fingers straight, 1.7 = closed
                self.data.ctrl[self.model.actuator(f"{prefix}_{motor}").id] = fingers
        self.data.qpos[self.qadr] = PARK
        mujoco.mj_forward(self.model, self.data)
        self.builtin = Body(directory, face).gravity(PARK)    # what the built-in controller would add
        self.command(PARK, np.zeros(17), KP, KD, np.zeros(17), 0.0)
        self.substeps = int(round(self.dt / self.model.opt.timestep))
        self.viewer = None
        if viewer:
            from mujoco import viewer as mujoco_viewer     # a plain `import mujoco.viewer` would shadow mujoco here
            self.viewer = mujoco_viewer.launch_passive(self.model, self.data)

    def state(self):
        return self.data.qpos[self.qadr].copy(), self.data.qvel[self.dadr].copy()

    def command(self, q, dq, kp, kd, tau, weight):
        self._command = tuple(np.array(v, float) for v in (q, dq, kp, kd, tau)) + (float(weight),)

    def tick(self):
        q_des, dq_des, kp, kd, tau, weight = self._command
        started = time.perf_counter()
        for _ in range(self.substeps):
            q, dq = self.state()
            ours = kp * (q_des - q) + kd * (dq_des - dq) + tau
            builtin = KP * (PARK - q) - KD * dq + self.builtin
            torque = weight * ours + (1 - weight) * builtin
            self.data.qfrc_applied[self.dadr] = np.clip(torque, -self.limit, self.limit)
            mujoco.mj_step(self.model, self.data)
        if self.viewer:
            self.viewer.sync()
            time.sleep(max(0.0, self.dt - (time.perf_counter() - started)))

    def contacts(self):
        """Touching pairs as (body, geom, body, geom, normal force in newtons)."""
        found = []
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            pair = []
            for geom in (contact.geom1, contact.geom2):
                pair += [self.model.body(self.model.geom_bodyid[geom]).name, self.model.geom(geom).name]
            found.append((*pair, float(wrench[0])))
        return found

    def close(self):
        if self.viewer:
            self.viewer.close()


class RealRobot:
    """The G1 through Unitree's SDK: reads rt/lowstate, writes rt/arm_sdk (as Unitree's example does)."""

    dt = 0.02

    def __init__(self, interface, domain=0):
        import unitree_sdk2py.core.channel as channel
        # Cyclone DDS 0.10.2 aborts on recent glibc when the SDK's tracing block is present (the
        # hackathon kit removes it the same way); it only controls a trace file.
        channel.ChannelConfigHasInterface = re.sub(r"<Tracing>.*?</Tracing>", "",
                                                   channel.ChannelConfigHasInterface, flags=re.S)
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        channel.ChannelFactoryInitialize(domain, interface)
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        self._crc = CRC()
        self._state = None
        self._stamp = 0.0
        self._next = None
        self._publisher = channel.ChannelPublisher("rt/arm_sdk", LowCmd_)
        self._publisher.Init()
        self._subscriber = channel.ChannelSubscriber("rt/lowstate", LowState_)
        self._subscriber.Init(self._on_state, 10)
        deadline = time.monotonic() + 5.0
        while self._state is None:
            if time.monotonic() > deadline:
                raise Abort(f"no rt/lowstate on {interface} (DDS domain {domain}) within 5 s")
            time.sleep(0.05)

    def _on_state(self, message):
        self._state = message
        self._stamp = time.monotonic()

    @property
    def raw(self):
        return self._state

    def state(self):
        if time.monotonic() - self._stamp > 0.5:
            raise Abort("rt/lowstate went silent for more than 0.5 s")
        motors = self._state.motor_state
        index = [MOTOR_INDEX[name] for name in JOINTS]
        return np.array([motors[i].q for i in index]), np.array([motors[i].dq for i in index])

    def command(self, q, dq, kp, kd, tau, weight):
        self._cmd.motor_cmd[WEIGHT_INDEX].q = float(np.clip(weight, 0.0, 1.0))
        for i, name in enumerate(JOINTS):
            motor = self._cmd.motor_cmd[MOTOR_INDEX[name]]
            motor.q, motor.dq, motor.kp, motor.kd, motor.tau = (float(q[i]), float(dq[i]), float(kp[i]),
                                                                 float(kd[i]), float(tau[i]))
        self._cmd.crc = self._crc.Crc(self._cmd)
        self._publisher.Write(self._cmd)

    def tick(self):
        now = time.perf_counter()
        self._next = now + self.dt if self._next is None else max(self._next + self.dt, now)
        time.sleep(max(0.0, self._next - time.perf_counter()))

    def close(self):
        pass


class Player:
    """Plays joint paths on a robot with a speed limit, gravity feedforward and safety checks.

    engage()   take the arms over where they are, ramping the blend weight up
    move()     follow knots; with a `guard` it holds position while the guard is true
    back_to()  retrace the way the arms came, as far as a pose they passed through
    release()  retrace all the way to where the arms were taken over, and hand them back

    Retracing matters next to the tray: a straight line home from a pose over the cavity would
    sweep the hand through the rail, while the way in is known to be clear. A failed check raises
    Abort; call release() in a finally block so the arms always go back the way they came.
    """

    def __init__(self, robot, body, speed=0.5, acceleration=1.5, feedforward=1.0, error_limit=0.30):
        self.robot, self.body = robot, body
        self.speed, self.acceleration = speed, acceleration
        self.feedforward, self.error_limit = feedforward, error_limit
        self.target = self.home = None
        self.trail = []
        self.weight = 0.0
        self.records = []
        self.label = "idle"
        self.clock = 0.0
        self._last = None

    def _send(self, q_des, gain=None, force=np.nan):
        q, dq = self.robot.state()
        kp = KP if gain is None else KP * gain
        tau = np.clip(self.feedforward * self.body.gravity(q_des), -0.8 * self.body.torque_limit,
                      0.8 * self.body.torque_limit)
        rate = np.zeros(17) if self._last is None else (q_des - self._last) / self.robot.dt
        self._last = q_des.copy()
        self.robot.label = self.label
        self.robot.command(q_des, rate, kp, KD, tau, self.weight)
        self.robot.tick()
        self.clock += self.robot.dt
        self.records.append((self.clock, self.label, self.weight, force, q, dq, q_des.copy(), tau))

    def engage(self, ramp=2.0):
        self.home, _ = self.robot.state()
        self.target = self.home.copy()
        self.trail = [self.home.copy()]
        self.label = "engage"
        steps = int(ramp / self.robot.dt)
        for step in range(steps):
            self.weight = (step + 1) / steps
            self._send(self.target)

    def _remember(self, pose):
        """Add a pose to the way back, cutting out any loop that returns to an earlier pose."""
        for i, earlier in enumerate(self.trail):
            if np.abs(earlier - pose).max() < 0.03:
                del self.trail[i + 1:]
                return
        self.trail.append(np.array(pose, float))

    def move(self, knots, label="move", speed=None, gain=None, guard=None, settle=0.0, remember=True):
        """Follow `knots` from the current target.

        `guard(q, q_des, kp)` returns (force estimate, blocked). While blocked the target stops
        advancing; after `settle` seconds of that, move() returns "guard". Otherwise "done".
        """
        knots = [self.body.clamp(np.asarray(knot, float)) for knot in knots]
        path = Polyline([self.target] + knots)
        speed = self.speed if speed is None else speed
        travel = velocity = held = 0.0
        passed = 0
        self.label = label
        try:
            while travel < path.length - 1e-6 or velocity > 1e-6:
                q, _ = self.robot.state()
                error = np.abs(self.target - q)
                if error.max() > self.error_limit:
                    raise Abort(f"{JOINTS[int(error.argmax())]} is {error.max():.2f} rad off its target during '{label}'")
                force, blocked = np.nan, False
                if guard is not None:
                    force, blocked = guard(q, self.target, KP if gain is None else KP * gain)
                    held = held + self.robot.dt if blocked else 0.0
                    if blocked and held >= settle:
                        return "guard"
                braking = np.sqrt(2 * self.acceleration * max(path.length - travel, 0.0))
                wanted = 0.0 if blocked else min(speed, braking)
                velocity += np.clip(wanted - velocity, -4 * self.acceleration * self.robot.dt,
                                    self.acceleration * self.robot.dt)
                travel = min(travel + velocity * self.robot.dt, path.length)
                if path.length - travel < 1e-6:
                    velocity = 0.0
                self.target = path.at(travel)
                self._send(self.target, gain, force)
                while remember and passed < len(knots) and path.marks[passed + 1] <= travel + 1e-9:
                    self._remember(knots[passed])
                    passed += 1
            return "done"
        except KeyboardInterrupt:
            raise Abort("stopped from the keyboard") from None
        finally:
            if remember:
                self._remember(self.target)

    def back_to(self, pose, label="back", gain=None):
        """Retrace the way the arms came until they are at `pose` again (a pose they passed through).

        Use this to leave a press: after a stop on the force limit the arm is somewhere along the
        descent, and only the part of the path above it is known to be free.
        """
        for i in range(len(self.trail) - 1, -1, -1):
            if np.abs(self.trail[i] - pose).max() < 0.03:
                return self.move(list(reversed(self.trail[i:-1])), label=label, gain=gain)
        raise Abort(f"cannot retrace during '{label}': the arms never passed through that pose")

    def hold(self, seconds, label="hold", gain=None):
        self.label = label
        for _ in range(int(seconds / self.robot.dt)):
            self._send(self.target, gain)

    def release(self, ramp=2.0):
        """Retrace to the take-over pose and hand the arms back. Safe to call after an Abort."""
        if self.target is None:
            return
        try:
            self.move(list(reversed(self.trail[:-1])), label="return", remember=False)
        except BaseException as problem:                         # still hand the arms back below
            print(f"return path interrupted ({problem}); handing back from here")
        self.label = "release"
        steps = int(ramp / self.robot.dt)
        for step in range(steps):
            self.weight = 1.0 - (step + 1) / steps
            try:
                self._send(self.target)
            except BaseException:
                break
        self.target = None

    def save(self, path):
        """Write the run as arrays: time, phase label, weight, press force, q, dq, q_des, feedforward."""
        if not self.records:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = list(zip(*self.records))
        np.savez_compressed(path, time=np.array(columns[0]), label=np.array(columns[1]), weight=np.array(columns[2]),
                            force=np.array(columns[3]), q=np.array(columns[4]), dq=np.array(columns[5]),
                            q_des=np.array(columns[6]), feedforward=np.array(columns[7]), joints=np.array(JOINTS))
        return path

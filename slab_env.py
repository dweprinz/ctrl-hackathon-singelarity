"""Training and planning environment: bring a badly placed insulation slab to where it can be pressed in.

The scene is the measured pair of trays with the calibrated flexible slab (flexible_slab.py). The
robot is left out: one force-limited block stands in for a hand, and it may only go where the
G1's hands reach. That keeps a step cheap (about 0.3 s of computing for 3 s of motion), and what
a policy learns here is something the robot can execute: "put a hand down here, on or beside the
slab, and move it this far that way".

    observation  what vision can deliver: where the slab's centre is relative to the cavity
                 (along and across the tray), its angle, and the share of sweeps left
    action       four numbers in [-1, 1]: where the hand comes down (2 numbers) and how it then
                 moves (2 numbers). A point on the slab presses on its top and drags it; a point
                 beside it pushes its side face. From one stance the point is picked inside the
                 region the hands reach, so every action can be carried out.

An episode ends when the slab's state can no longer be changed by sliding it:

    seated          flat in the cavity                                   the goal
    near edge up    far edge in the cavity, near edge on the near rail   what press.py starts from
    in, one end up  in the cavity but one end rides on an end rail       needs a press at that end
    far edge up     near edge in, far edge on the far rail               out of reach from the front
    off             it left the trays

The first two count as success. To get "near edge up" on purpose, the slab has to end up about a
centimetre towards the robot, so the far edge drops first; the reward steers there.

By default the hand is limited to what the robot reaches from ONE standing position, centred on
the outer long side of the target tray (--stance front), so a policy can be tested without
walking between sweeps. --stance any allows every side of the two-tray block.

    python slab_env.py demo                          one episode with the look-ahead planner
    python slab_env.py evaluate --episodes 48        random vs planner (add --policy FILE for PPO)
    python slab_env.py train --steps 400000          PPO; needs gymnasium and stable-baselines3
    python slab_env.py act --policy FILE --along-cm 4 --across-cm -6 --yaw-deg 20
                                                     one decision from a measured pose, no simulation

The planner tries a handful of sweeps in a copy of the simulation and keeps the best. It needs no
training, and it is the baseline a learned policy has to beat.

Nothing about friction is measured yet, so every episode draws its own values (RANGES below):
timber against slab, hand against slab, slab mass, and how stiff the slab is. MuJoCo takes the
larger friction of two touching geoms unless one has priority, so the trays and the hand are
given priority and carry the values. Replace the ranges when the team's measurements are in.

How this differs from the real thing:
  - The sim slab has 2 mm of clearance and drops in by itself once square. The real one is the
    cavity's size exactly, so it will sit on the rims until pressed.
  - A side push meets a hard face here; real wool gives about 2 cm under 5 N.
  - Dragging from the top works here because the hand sinks into the pads. By friction alone it
    would need more downward force than the hand has. Treat drags as the least certain move.
  - No arms (reach is a region, not kinematics), no lifting, no bending across the slab's width.
"""

import argparse
from copy import deepcopy
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

try:                                          # derck/generate-mesh keeps the scenes in the sim package
    from sim import panel_scene
    from sim.flexible_slab import SEGMENTS, add_flexible_slab as rigid_slab
except ImportError:
    try:                                      # before that refactor they were top-level modules
        import panel_scene
        from flexible_slab import SEGMENTS, add_flexible_slab as rigid_slab
    except ImportError:
        sys.exit("slab_env.py builds on the tray scene and flexible slab from the branch derck/generate-mesh "
                 "(sim/panel_scene.py, sim/flexible_slab.py). Run it from a checkout that has them, or put one "
                 "on PYTHONPATH.")

import slab_policy
from slab_policy import (AIM, DEPTH, HALF_BLOCK, HALF_LENGTH, POSE_SCALE, SHORTEST, SLAB, SWEEP, TARGET, TRAY, decide,
                         load_policy, observation, policy_inputs, policy_outputs, reachable, ready_to_press,
                         sweep_from_action, sweeps_from_action, sweeps_from_switch, wrap)

DIMS = json.loads((panel_scene.ASSETS / "dimensions.json").read_text())
for key in ("outer_length", "outer_width", "inner_length", "inner_width", "cavity_depth", "rim_width"):
    assert abs(DIMS[key] - TRAY[key]) < 1e-9, f"slab_policy.TRAY['{key}'] no longer matches the measured dimensions"
HAND = np.array([0.045, 0.045, 0.06])         # half-sizes of the block that stands in for a hand
SPEED = 0.10                                  # sweep speed, m/s
PUSH, PRESS = 25.0, 22.0                      # most the hand pushes sideways and presses down, newtons; each
                                              # episode draws its own press force (below)
RANGES = {"timber_friction": (1.1, 1.5),      # slab on the rims and walls. Tilt test on the rig: a slab resting on a
                                              # long rail and an end rail, nothing over the cavity, slid along the
                                              # rail at 54 degrees; in simulation that is a friction of 1.3
          "hand_friction": (0.6, 1.4),        # hand on slab                          (unmeasured)
          "batt_friction": (0.6, 1.2),        # slab on installed batt (scenario 2)   (unmeasured)
          "mass": (0.95, 1.05),               # times 1.478 kg; the two weighed slabs differ by 5%
          "pad_stiffness": (0.7, 1.4),        # times the value from the bottle test
          "bending": (0.8, 1.25),             # times the value from the overhang tests
          "press_force": (12.0, 22.0),        # newtons the hand presses down with: press.py stops a hand that
                                              # meets 20 N on its way down, and its force estimate is rough
          "push_force": (12.0, 25.0)}         # newtons a hand pushes sideways with. With the real arm in the scene
                                              # (sim/level_b_eval.py) a push puts about 20 N on the fingers
TRAY_GIVE = {"solimp": (0.3, 0.95, 0.02, 0.5, 2.0), "solref": (0.02, 1.0)}     # see build_model, slab "mix"
STAND_CLEAR = 0.10                            # metres: with the robot 20 cm from the tray, a slab that hangs further
                                              # than this over the tray's near edge is in the robot's own space
NOISE = (0.004, np.radians(1.0))              # what a camera adds to the pose: metres, radians
# The other camera model ("confidence", the same numbers as slab_mjlab.py): each episode draws a quality u
# in [0, 1]. Every measurement then jitters by 0.5 to 3 cm and 1 to 8 degrees, growing with u, and the
# policy is told 1 - 0.9 u as a sixth input. A bias for the whole episode (how well tray and robot are
# registered: 8 mm, 1.5 degrees) comes on top and is not reported.
CAMERA = {"jitter": ((0.005, 0.030), (np.radians(1.0), np.radians(8.0))), "bias": (0.008, np.radians(1.5))}
KINDS = ("diagonal", "toward", "away", "along")
REWARD = {"seated": 4.0, "near edge up": 3.0, "in, one end up": 2.0, "far edge up": -1.5, "off": -3.0}
SUCCESS = ("seated", "near edge up")


def overhang(offset, yaw):
    """How far the slab's nearest corner hangs over the tray block's near edge, metres (negative:
    it does not), for a slab whose centre is `offset` from the cavity's centre, turned by `yaw`."""
    nearest = TARGET[1] + offset[1] - SLAB[0] * abs(np.sin(yaw)) - SLAB[1] * abs(np.cos(yaw))
    return float(-HALF_BLOCK - nearest)


def build_model(rim_height=0.798, slab="bends", hands=1, filled_tray=False):
    """The team's tray scene with fixed trays, a free slab and one or two force-limited hands
    ("hand", and with two: "hand" is the left one and "hand2" the right one).

    slab: "bends" is slab_model.py's strip slab, which bends along its length and across its
    width, so that a slab spanning the cavity sags in the middle; "mix" is slab_model.py's softer
    version of Derck's "biaxial". The models of sim/flexible_slab.py can be chosen by name for
    comparison: "legacy" (also "rigid": bends along its length only), "coupled-strips", "biaxial",
    "biaxial-firm".
    filled_tray: the second tray holds a seated slab, for the scenario where the slab to place
    lies on top of it.
    """
    theirs = {"rigid": "legacy", "legacy": "legacy", "coupled-strips": "coupled-strips", "biaxial": "biaxial",
              "biaxial-firm": "biaxial-firm"}
    if slab not in ("bends", "mix") and slab not in theirs:
        raise ValueError(f"slab {slab!r}: use bends, mix, or one of {', '.join(theirs)}")
    installed = panel_scene.add_flexible_slab
    if slab == "bends":
        import slab_model
        panel_scene.add_flexible_slab = lambda body, dims, deformable=None, **_: slab_model.add_flexible_slab(body, dims, deformable)
    elif slab == "mix":                       # needs the scene's tendon section, which "biaxial" makes it create
        import slab_model
        panel_scene.add_flexible_slab = lambda body, dims, deformable=None, tendons=None, **_: \
            slab_model.add_mixed_slab(body, dims, deformable, tendons=tendons)
    else:
        panel_scene.add_flexible_slab = rigid_slab
    try:
        root = panel_scene.scene_xml(rim_height, slab_model=theirs.get(slab, "biaxial" if slab == "mix" else "coupled-strips"))
    finally:
        panel_scene.add_flexible_slab = installed
    # The scene pairs slab and tray geoms with a fixed friction. Without the pairs the tray geoms'
    # own friction applies (they take priority), which is what gets drawn anew every episode.
    contacts = root.find("contact")
    if contacts is not None:
        root.remove(contacts)
    world, equality = root.find("worldbody"), root.find("equality")
    if filled_tray:
        fill = deepcopy(world.find("body[@name='slab']"))
        fill.remove(fill.find("freejoint"))
        fill.set("pos", panel_scene.vec((0, 0, DIMS["outer_depth"] / 2 - DEPTH / 2)))
        for section in fill.iter("body"):
            for hinge in section.findall("joint[@type='hinge']"):
                section.remove(hinge)
        for node in fill.iter():
            name = node.get("name")
            if name:
                node.set("name", "installed_" + name)
            if node.tag == "geom":
                if name and name.startswith("pad_surface_"):
                    node.set("priority", "1")
                    node.set("friction", "0.8 .01 .001")
                    node.set("contype", "1")
                    node.set("conaffinity", "2")
                else:
                    node.set("contype", "0")
                    node.set("conaffinity", "0")
        world.find("body[@name='panel_2']").append(fill)
        # Keep the default slab pose over panel_1 so initial mj_forward has no overlap with panel_2's batt.
        world.find("body[@name='slab']").set("pos", panel_scene.vec((0, TARGET[1], rim_height + DEPTH / 2 + 0.02)))
        skins = root.find("deformable")
        if skins is not None:
            skin = deepcopy(skins.find("skin[@name='slab_surface']"))
            skin.set("name", "installed_surface")
            for bone in skin.findall("bone"):
                bone.set("body", "installed_" + bone.get("body"))
            skins.append(skin)
    for name in ("panel_1", "panel_2"):       # the trays do not move here: drop their joints and holders
        body = world.find(f"body[@name='{name}']")
        body.remove(body.find("freejoint"))
        world.remove(world.find(f"body[@name='{name}_handle']"))
        equality.remove(equality.find(f"weld[@name='{name}_hold']"))
    world.remove(world.find("body[@name='slab_handle']"))
    equality.remove(equality.find("weld[@name='slab_hold']"))
    actuator = ET.SubElement(root, "actuator")
    for name in ("hand", "hand2")[:hands]:
        hand = ET.SubElement(world, "body", name=name, pos=f"0 0 {rim_height}", gravcomp="1")
        for axis, vector, limit in (("x", "1 0 0", PUSH), ("y", "0 1 0", PUSH), ("z", "0 0 1", PRESS)):
            ET.SubElement(hand, "joint", name=f"{name}_{axis}", type="slide", axis=vector, damping="20")
            ET.SubElement(actuator, "position", name=f"{name}_{axis}", joint=f"{name}_{axis}", kp="1500",
                          forcerange=f"{-limit} {limit}")
        ET.SubElement(hand, "geom", name=name, type="box", size=panel_scene.vec(HAND), mass="0.6", contype="1",
                      conaffinity="3", rgba=".85 .85 .9 1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Friction that holds. With MuJoCo's defaults (pyramidal cone, equal impedances) a slab that should
    # stay put up to 8.7 N crept 13 mm in 10 s at half that force and slid away when pulled diagonally at
    # 80% of it. With these two settings it moves 1 to 2 mm in 10 s and the direction no longer matters.
    model.opt.cone, model.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    if slab == "mix":
        # Real wool crushes where a corner presses on timber; rigid boxes cannot, and then a lined-up slab
        # jams on its cross-section diagonal and no press seats it. So the mixed slab's contacts with the
        # trays give by about 2 cm. The tray geoms take priority, so their numbers are the ones that count.
        # A guess until the rig's push-in force is measured.
        trays = [geom for geom in range(model.ngeom) if model.geom(geom).name.startswith("panel_")]
        model.geom_solimp[trays], model.geom_solref[trays] = TRAY_GIVE["solimp"], TRAY_GIVE["solref"]
    return model


class SlabEnv:
    """reset() puts the slab somewhere wrong; step(action) sweeps the hand(s) once."""

    def __init__(self, stance="front", rim_height=0.798, horizon=10, noise=True, drags=True, camera="fixed", slab="bends",
                 hands=1, filled_tray=False, with_history=False, bimanual=False, slab_model=None, ends=None):
        """drags=False: a sweep that starts on top of the slab does nothing (push-only).
        camera: "fixed" (NOISE on every pose) or "confidence" (CAMERA, and a sixth observation).
        slab: the slab model (see build_model); slab_model is another name for it.
        hands: 1 (an action is 4 numbers, one hand sweeps) or 2 (both hands at once, front stance
        only: 8 numbers, or 5 with a switch for the mirrored other hand); bimanual=True means 2.
        filled_tray: the second tray holds a seated slab (start kind "seam").
        with_history: the observation has 12 numbers, see slab_policy.observation().
        ends: the outcomes that end an episode. By default every outcome but "on top" does. With
        ("seated", "off") the episode goes on after the far edge has dropped in, so that a push can
        square the slab and seat it; an outcome's reward is paid once, when the slab gets there."""
        hands, slab = (2 if bimanual else hands), (slab_model or slab)
        if hands == 2 and stance != "front":
            raise ValueError("two hands are only defined for the front stance")
        self.model = build_model(rim_height, slab, hands, filled_tray)
        self.data = mujoco.MjData(self.model)
        self.rim, self.stance, self.horizon, self.noise = rim_height, stance, horizon, noise
        self.drags, self.camera, self.quality, self.bias, self.kind = drags, camera, 0.0, (np.zeros(2), 0.0), None
        self.filled_tray, self.with_history, self.bimanual = filled_tray, with_history, hands == 2
        self.ending, self.was = (None if ends is None else tuple(ends)), "on top"
        self._last_action, self._prev_obs, self._delta_obs = np.zeros(4, np.float32), None, (np.zeros(2, np.float32), 0.0)
        model = self.model
        self.slab = model.body("slab").id
        self.ends = [model.body("section_0").id, model.body(f"section_{SEGMENTS - 1}").id]
        # Slabs that fold across their width: the strips along the two long edges, at both ends and the middle.
        # They are called section_<i>_side<col> in slab_model.py's strip slab and section_<i>_<col> in the others.
        self.sides, self.strip = None, (DIMS["inner_width"] - 0.004) / 3
        every = {model.body(b).name for b in range(model.nbody)}
        for pattern in ("section_{}_side{}", "section_{}_{}"):
            wanted = [[pattern.format(index, column) for column in (0, 2)] for index in (0, SEGMENTS // 2, SEGMENTS - 1)]
            if all(name in every for pair in wanted for name in pair):
                self.sides = [[model.body(name).id for name in pair] for pair in wanted]
                break
        self.slab_q = model.joint("slab_free").qposadr[0]
        self.hands, hand_names = hands, ("hand", "hand2")[:hands]
        self.hands_q = [np.array([model.joint(f"{name}_{a}").qposadr[0] for a in "xyz"]) for name in hand_names]
        self.hands_v = [np.array([model.joint(f"{name}_{a}").dofadr[0] for a in "xyz"]) for name in hand_names]
        self.hands_u = [np.array([model.actuator(f"{name}_{a}").id for a in "xyz"]) for name in hand_names]
        self.hand_q, self.hand_v, self.hand_u = self.hands_q[0], self.hands_v[0], self.hands_u[0]
        self.parked = [(0.0, -1.2)] if hands == 1 else [(-0.3, -1.2), (0.3, -1.2)]      # where hands wait between sweeps
        self.park = 0.45                      # hand height above the rim between sweeps
        self.on_rails, self.seated_z = rim_height + DEPTH / 2, rim_height - DEPTH / 2
        self.steps = 0
        self.rng = np.random.default_rng()
        # What gets redrawn per episode. Trays and hand take priority, so their friction is the one used.
        names = [model.body(b).name for b in range(model.nbody)]
        self.slab_bodies = np.array([b for b, n in enumerate(names) if n.startswith(("slab", "section_", "pad_"))])
        self.tray_geoms = np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith("panel_")])
        self.installed_geoms = np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith("installed_")], dtype=int)
        self.hand_geoms = np.array([model.geom(name).id for name in hand_names])
        self.hand_geom = self.hand_geoms[0]
        model.geom_priority[self.tray_geoms], model.geom_priority[self.hand_geoms] = 1, 2
        if len(self.installed_geoms):
            model.geom_priority[self.installed_geoms] = 1
        owner = [names[b] for b in model.jnt_bodyid]
        self.pad_joints = np.array([j for j, n in enumerate(owner) if n.startswith("pad_")])
        self.hinge_joints = np.array([j for j, n in enumerate(owner) if n.startswith("section_")])
        self.nominal = {"mass": model.body_mass[self.slab_bodies].copy(), "inertia": model.body_inertia[self.slab_bodies].copy(),
                        "pad": model.jnt_stiffness[self.pad_joints].copy(), "hinge": model.jnt_stiffness[self.hinge_joints].copy()}
        self.drawn = {}
        self._last_action = np.zeros(4, dtype=np.float32)
        self._prev_obs = None
        self._delta_obs = (np.zeros(2, dtype=np.float32), 0.0)

    # ---- state
    def pose(self):
        """Slab centre relative to the target cavity (m along, m across) and its yaw (rad).

        The yaw is taken modulo half a turn: the slab looks the same turned end for end, and that
        is also all a camera can tell.
        """
        rotation = self.data.xmat[self.slab].reshape(3, 3)
        return self.data.xpos[self.slab][:2] - TARGET, wrap(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def heights(self):
        """How far above their seated height the slab's long edges are (m), at its two ends and its
        middle: a 3 x 2 array of (near edge, far edge). Seated is 0, lying on the rims is one
        cavity depth. Measuring at the ends as well means an edge only counts as "in" when it is
        in along its whole length, which it cannot be unless the slab is lined up."""
        rows = []
        if self.sides is not None:            # the edge strips fold, so each long edge is read off its own strip
            for strips in self.sides:
                edges = [self.data.xpos[body] + side * self.strip / 2 * self.data.xmat[body].reshape(3, 3)[:, 1]
                         for body, side in zip(strips, (-1, 1))]
                edges.sort(key=lambda point: point[1])                    # the one nearer the robot first
                rows.append([edges[0][2], edges[1][2]])
            return np.array(rows) - self.seated_z
        for body in (self.ends[0], self.slab, self.ends[1]):
            rotation, centre = self.data.xmat[body].reshape(3, 3), self.data.xpos[body]
            across = rotation[:, 1] * np.sign(rotation[1, 1] or 1.0)      # pointing away from the robot
            rows.append([(centre - SLAB[1] * across)[2], (centre + SLAB[1] * across)[2]])
        return np.array(rows) - self.seated_z

    def outcome(self):
        """The state the slab is in: one of the five in the module description, or "on top"."""
        edges = self.heights()
        near, far = edges[:, 0], edges[:, 1]
        offset, _ = self.pose()
        if edges[1].mean() < -0.15 or abs(offset[0]) > 0.9 or abs(offset[1]) > 0.7:
            return "off"
        if edges.max() < 0.02:
            return "seated"
        if edges[1].max() < 0.02 and (edges[0].max() < 0.02 or edges[2].max() < 0.02):
            return "in, one end up"
        if far.max() < 0.03 and near.min() > 0.05:
            return "near edge up"
        if near.max() < 0.03 and far.min() > 0.05:
            return "far edge up"
        return "on top"

    def error(self):
        offset, yaw = self.pose()
        return float(np.hypot(*(offset - AIM)) / 0.10 + abs(yaw) / 0.35)

    def observe(self):
        offset, yaw = self.pose()
        confidence = None
        if self.camera == "confidence":
            confidence = 1 - 0.9 * self.quality
            if self.noise:
                (near, far), (small, large) = CAMERA["jitter"]
                offset = offset + self.bias[0] + self.rng.normal(0, near + self.quality * (far - near), 2)
                yaw = yaw + self.bias[1] + self.rng.normal(0, small + self.quality * (large - small))
        elif self.noise:
            offset, yaw = offset + self.rng.normal(0, NOISE[0], 2), yaw + self.rng.normal(0, NOISE[1])
        if not self.with_history:
            return observation(offset, yaw, 1 - self.steps / self.horizon, confidence)
        if self._prev_obs is not None:                            # how the seen pose changed since the last look
            self._delta_obs = (offset - self._prev_obs[0], wrap(yaw - self._prev_obs[1]))
        self._prev_obs = (offset.copy(), float(yaw))
        return observation(offset, yaw, 1 - self.steps / self.horizon, confidence,
                           history=(self._last_action, self._delta_obs[0], self._delta_obs[1]))

    def snapshot(self):
        state = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        return state, self.steps, self.was, self._last_action.copy(), self._prev_obs, self._delta_obs

    def restore(self, saved):
        mujoco.mj_setState(self.model, self.data, saved[0], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        self.steps, self.was, self._last_action, self._prev_obs, self._delta_obs = saved[1], saved[2], saved[3].copy(), saved[4], saved[5]

    def reachable(self, x, y):
        return reachable(self.stance, x, y)

    # ---- episodes
    def _place_hand(self, x, y, hand=0):
        self.data.qpos[self.hands_q[hand]] = self.data.ctrl[self.hands_u[hand]] = (x, y, self.park + HAND[2])
        self.data.qvel[self.hands_v[hand]] = 0

    def _park(self):
        for hand, (x, y) in enumerate(self.parked):
            self._place_hand(x, y, hand)

    def _draw_physics(self):
        """New friction, mass and stiffness for this episode, from RANGES."""
        self.drawn = {key: float(self.rng.uniform(*span)) for key, span in RANGES.items()}
        model = self.model
        model.geom_friction[self.tray_geoms, 0] = self.drawn["timber_friction"]
        if len(self.installed_geoms):
            model.geom_friction[self.installed_geoms, 0] = self.drawn["batt_friction"]
        model.geom_friction[self.hand_geoms, 0] = self.drawn["hand_friction"]
        model.body_mass[self.slab_bodies] = self.nominal["mass"] * self.drawn["mass"]
        model.body_inertia[self.slab_bodies] = self.nominal["inertia"] * self.drawn["mass"]
        model.jnt_stiffness[self.pad_joints] = self.nominal["pad"] * self.drawn["pad_stiffness"]
        model.jnt_stiffness[self.hinge_joints] = self.nominal["hinge"] * self.drawn["bending"]
        for controls in self.hands_u:
            model.actuator_forcerange[controls[:2]] = (-self.drawn["push_force"], self.drawn["push_force"])
            model.actuator_forcerange[controls[2]] = (-self.drawn["press_force"], self.drawn["press_force"])

    def reset(self, seed=None, case="any"):
        """Lay the slab down wrongly and let it settle.

        `case`: diagonal (turned 10 to 30 degrees), toward (up to 22 cm towards the robot, hanging
        over the near side), away (up to 15 cm too far), along (up to 20 cm along the tray), seam
        (18 to 34 cm too far: lying across the seam onto the filled second tray), any of the first
        four ("any"; with a filled tray that means seam), or several to draw from, joined by
        commas. Starts that already ended up in the cavity or off the trays are redrawn.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        wide = 1.6 if self.stance != "front" else 1.0             # one stance cannot fetch from as far away
        kinds = list(KINDS) if case == "any" else case.split(",")
        turn = None if case == "any" or seed is None else kinds[seed % len(kinds)]   # a list of kinds is gone through in turn
        while True:
            kind = "seam" if case == "any" and self.filled_tray else (turn or self.rng.choice(kinds))
            sign = self.rng.choice([-1, 1], size=2)
            offset = np.array([self.rng.uniform(-0.05, 0.05), self.rng.uniform(-0.06, 0.04)])
            yaw = sign[0] * np.radians(self.rng.uniform(0, 6))
            if kind == "seam":
                offset[1] = self.rng.uniform(0.18, 0.34)
            elif kind == "diagonal":
                yaw = sign[0] * np.radians(self.rng.uniform(10, 30 * wide))
            elif kind == "toward":
                offset[1] = -self.rng.uniform(0.06, 0.22)
            elif kind == "away":
                offset[1] = self.rng.uniform(0.05, 0.15 * wide)
            else:
                offset[0] = sign[1] * self.rng.uniform(0.06, 0.20 * wide)
            if self.stance == "front" and overhang(offset, yaw) > STAND_CLEAR:
                continue                                          # the robot could not be standing there: draw again
            mujoco.mj_resetData(self.model, self.data)
            self._draw_physics()
            self.data.qpos[self.slab_q:self.slab_q + 7] = (*(TARGET + offset), self.on_rails + 0.01,
                                                           np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
            self._park()
            mujoco.mj_step(self.model, self.data, nstep=500)
            if self.outcome() == "on top":
                break
        self.steps, self.kind, self.was = 0, str(kind), "on top"
        if self.camera == "confidence":                           # this episode's camera
            self.quality = float(self.rng.uniform())
            self.bias = (self.rng.normal(0, CAMERA["bias"][0], 2), float(self.rng.normal(0, CAMERA["bias"][1])))
        self._last_action, self._prev_obs, self._delta_obs = np.zeros(4, np.float32), None, (np.zeros(2, np.float32), 0.0)
        return self.observe()

    def sweep(self, x, y, height, heading, length):
        """Bring the hand down at (x, y) with its underside `height` above the rim, then move it
        `length` along `heading`. Returns False, and does nothing, if the hand cannot reach."""
        end = np.array([x + length * np.cos(heading), y + length * np.sin(heading)])
        if not (self.reachable(x, y) and self.reachable(*end)):
            return False
        top, low = self.park + HAND[2], height + HAND[2]
        self._place_hand(x, y)
        start = np.array([x, y, top])
        for seconds, goal in ((0.5, (x, y, low)), (max(length / SPEED, 0.05) + 0.2, (*end, low)), (0.4, (*end, top))):
            ticks = int(seconds / (10 * self.model.opt.timestep))
            for tick in range(ticks):
                blend = min(1.0, (tick + 1) / max(ticks - 10, 1))        # arrive a little early, then hold
                self.data.ctrl[self.hand_u] = start + (np.array(goal) - start) * blend
                mujoco.mj_step(self.model, self.data, nstep=10)
            start = np.array(goal)
        self._place_hand(0.0, -1.2)
        mujoco.mj_step(self.model, self.data, nstep=250)
        return True

    def sweep_both(self, sweeps, roles):
        """Both hands at once. `sweeps` holds each hand's (x, y, height, heading, length), the left
        hand's first; `roles` says per hand "move" (a push or a drag), "hold" (come down and stay
        while the other hand moves) or None (stay up).

        The hands come down together and move at the same speed from the same instant. A hand
        that is done before the other, or that only holds, stays where it is until the other has
        finished, so it works as a stop or a pivot. Then both lift. Returns the roles carried out;
        nothing happens unless at least one hand moves within reach.
        """
        plans = []
        for (x, y, height, heading, length), role in zip(sweeps, roles):
            travel = length if role == "move" else 0.0
            end = np.array([x + travel * np.cos(heading), y + travel * np.sin(heading)])
            reach = role is not None and self.reachable(x, y) and self.reachable(*end)
            plans.append((np.array([x, y]), end, height + HAND[2], travel, role) if reach else None)
        if not any(plan and plan[4] == "move" for plan in plans):
            return [None, None]
        top, tick_time = self.park + HAND[2], 10 * self.model.opt.timestep
        acting = [(hand, plan) for hand, plan in enumerate(plans) if plan]
        for hand, plan in acting:
            self._place_hand(*plan[0], hand)
        ticks = int(0.5 / tick_time)                              # down
        for tick in range(ticks):
            blend = min(1.0, (tick + 1) / max(ticks - 10, 1))
            for hand, plan in acting:
                self.data.ctrl[self.hands_u[hand]] = (*plan[0], top + (plan[2] - top) * blend)
            mujoco.mj_step(self.model, self.data, nstep=10)
        own = {hand: int((max(plan[3] / SPEED, 0.05) + 0.2) / tick_time) for hand, plan in acting}
        for tick in range(max(own.values())):                     # along: each at SPEED, the shorter one then holds
            for hand, plan in acting:
                blend = min(1.0, (tick + 1) / max(own[hand] - 10, 1))
                self.data.ctrl[self.hands_u[hand]] = (*(plan[0] + (plan[1] - plan[0]) * blend), plan[2])
            mujoco.mj_step(self.model, self.data, nstep=10)
        ticks = int(0.4 / tick_time)                              # up
        for tick in range(ticks):
            blend = min(1.0, (tick + 1) / max(ticks - 10, 1))
            for hand, plan in acting:
                self.data.ctrl[self.hands_u[hand]] = (*plan[1], plan[2] + (top - plan[2]) * blend)
            mujoco.mj_step(self.model, self.data, nstep=10)
        self._park()
        mujoco.mj_step(self.model, self.data, nstep=250)
        return [plan[4] if plan else None for plan in plans]

    def over(self, outcome):
        """Whether this outcome ends the episode (see `ends`)."""
        return outcome != "on top" if self.ending is None else outcome in self.ending

    def roles(self, sweeps):
        """What each hand does with its sweep (x, y, height, heading, length, on_top): "move" for a
        push beside the slab or, if drags are allowed, a drag on top; "hold" for a hand that comes
        down on top and moves less than SHORTEST (it presses there while the other hand moves);
        None for a hand that stays up."""
        chosen = []
        for *_, length, on_top in sweeps:
            if length >= SHORTEST:
                chosen.append("move" if self.drags or not on_top else None)
            else:
                chosen.append("hold" if on_top else None)
        return chosen

    def step(self, action):
        """One sweep. Returns the usual (observation, reward, terminated, truncated, info)."""
        self._last_action = np.clip(np.asarray(action, np.float32), -1, 1)[:4]
        if self.hands == 2:
            return self._step_both(action)
        action = np.asarray(action, float)[:4]                    # a fifth number (the mirror switch) needs two hands
        x, y, height, heading, length, on_top = sweep_from_action(action, *self.pose(), self.stance)
        before = self.error()
        valid = (self.drags or not on_top) and self.sweep(x, y, height, heading, length)
        self.steps += 1
        outcome = self.outcome()
        reward = before - self.error() - 0.02 - (0.0 if valid else 0.1) + (REWARD.get(outcome, 0.0) if outcome != self.was else 0.0)
        self.was = outcome
        offset, yaw = self.pose()
        info = {"valid": valid, "outcome": outcome, "success": outcome in SUCCESS, "on_top": on_top,
                "bimanual": False,
                "sweep": [round(v, 3) for v in (x, y, height, heading, length)],
                "offset_cm": (100 * offset).round(1).tolist(), "yaw_deg": round(float(np.degrees(yaw)), 1)}
        return self.observe(), float(reward), self.over(outcome), self.steps >= self.horizon, info

    def _step_both(self, action):
        """Two hands: 8 numbers (each hand its own four) or 5 (one hand's four and the mirror switch)."""
        sweeps = (sweeps_from_switch if len(action) == 5 else sweeps_from_action)(action, *self.pose())
        before = self.error()
        roles = self.roles(sweeps)
        if len(action) == 5 and action[4] > 0 and roles != ["move", "move"]:
            roles = [None, None]                                  # the mirrored pair moves together or not at all
        done = self.sweep_both([sweep[:5] for sweep in sweeps], roles)
        valid = "move" in done
        self.steps += 1
        outcome = self.outcome()
        reward = before - self.error() - 0.02 - (0.0 if valid else 0.1) + (REWARD.get(outcome, 0.0) if outcome != self.was else 0.0)
        self.was = outcome
        offset, yaw = self.pose()
        moved = [sweep for sweep, role in zip(sweeps, done) if role == "move"] or sweeps
        info = {"valid": valid, "outcome": outcome, "success": outcome in SUCCESS, "on_top": bool(moved[0][5]),
                "bimanual": done.count("move") == 2,
                "sweep": [round(v, 3) for v in moved[0][:5]],          # one moving hand's sweep, for tools that draw one
                "sweeps": [[round(v, 3) for v in sweep[:5]] for sweep in sweeps], "roles": done,
                "offset_cm": (100 * offset).round(1).tolist(), "yaw_deg": round(float(np.degrees(yaw)), 1)}
        return self.observe(), float(reward), self.over(outcome), self.steps >= self.horizon, info


def look_ahead(env, rng, candidates=16):
    """Try `candidates` random sweeps in the simulation from the present state; return the best."""
    saved, best, best_reward = env.snapshot(), None, -np.inf
    for _ in range(candidates):
        for _ in range(50):                                      # only sweeps the hand can actually make
            if env.hands == 2:                                    # with two hands: at least one of them moves
                action = rng.uniform(-1, 1, 8)
                sweeps = sweeps_from_action(action, *env.pose())
                if any(role == "move" and env.reachable(x, y) and env.reachable(x + length * np.cos(heading), y + length * np.sin(heading))
                       for (x, y, _, heading, length, _), role in zip(sweeps, env.roles(sweeps))):
                    break
                continue
            action = rng.uniform(-1, 1, 4)
            x, y, _, heading, length, on_top = sweep_from_action(action, *env.pose(), env.stance)
            if (env.drags or not on_top) and env.reachable(x, y) \
                    and env.reachable(x + length * np.cos(heading), y + length * np.sin(heading)):
                break
        _, reward, _, _, _ = env.step(action)
        env.restore(saved)
        if reward > best_reward:
            best, best_reward = action, reward
    return best


class Seen:
    """What a policy is shown each step: the environment's observation, and for a 12-input policy
    (derck/generate-mesh) also its last action and how the seen pose changed since the last look."""

    def __init__(self, model):
        self.history = model is not None and policy_inputs(model) == 12
        self.last, self.before = np.zeros(4), None

    def __call__(self, obs):
        if not self.history:
            return obs
        pose = (obs[:2] * POSE_SCALE, float(np.arctan2(obs[2], obs[3]) / 2))
        moved, turned = (np.zeros(2), 0.0) if self.before is None else (pose[0] - self.before[0], wrap(pose[1] - self.before[1]))
        self.before = pose
        return np.concatenate([obs, self.last, moved / POSE_SCALE, [wrap(turned) / 0.5]]).astype(np.float32)

    def acted(self, action):
        self.last = np.clip(np.asarray(action, float)[:4], -1, 1)


def episode(arguments):
    """One episode with a named policy. Returns (outcome, sweeps used, in line, stop, kind of start).

    in line: the slab's true pose satisfied ready_to_press at some point, whether or not its far
    edge then dropped in. stop: what the robot's stop rule would have done, which is to stop the
    first time the pose it SEES satisfies ready_to_press: ("in line" or "out of line" by the true
    pose, sweeps made by then), or None if it never stopped. The episode itself runs on regardless.
    """
    policy, seed, case, candidates, stance, sample, drags, slab, hands, filled, ends, horizon = arguments
    model = load_policy(policy) if policy not in ("random", "planner") else None
    camera = "confidence" if model is not None and policy_inputs(model) == 6 else "fixed"
    hands = hands if model is None else (1 if policy_outputs(model) == 4 else 2)
    env = SlabEnv(stance, horizon=horizon, drags=drags, camera=camera, slab=slab, hands=hands, filled_tray=filled, ends=ends)
    rng = np.random.default_rng(seed + 1000)
    obs = env.reset(seed=seed, case=case)
    info, used, seen, shown = {"outcome": "on top"}, 0, {"in line": False, "stop": None}, Seen(model)

    def look(sweeps):
        true = ready_to_press(*env.pose())
        seen["in line"] = seen["in line"] or true
        if seen["stop"] is None and ready_to_press(obs[:2] * POSE_SCALE, np.arctan2(obs[2], obs[3]) / 2):
            seen["stop"] = ("in line" if true else "out of line", sweeps)

    look(0)
    for used in range(1, env.horizon + 1):
        if model is not None:
            action = model.predict(shown(obs), deterministic=not sample)[0]
            shown.acted(action)
        else:
            action = look_ahead(env, rng, candidates) if policy == "planner" else rng.uniform(-1, 1, 4 * hands)
        obs, _, terminated, truncated, info = env.step(action)
        look(used)
        if terminated or truncated:
            break
    return info["outcome"], used, seen["in line"], seen["stop"], env.kind


def describe(env):
    offset, yaw = env.pose()
    return (f"{100 * offset[0]:+5.1f} cm along, {100 * offset[1]:+5.1f} cm across, turned {np.degrees(yaw):+5.1f} deg"
            f"  [{env.outcome()}]")


def describe_sweep(x, y, height, heading, length, on_top):
    kind = "press on top and drag" if on_top else "push the side"
    return (f"{kind}: hand down at ({x:+.2f}, {y:+.2f}) m, underside {100 * height:.0f} cm above the rim, "
            f"then {100 * length:.0f} cm towards {np.degrees(heading):+.0f} deg")


def make_gym(stance, hands=1):
    """The same environment behind the Gymnasium interface, for off-the-shelf RL libraries."""
    import gymnasium

    class SlabGym(gymnasium.Env):
        def __init__(self):
            self.env = SlabEnv(stance, hands=hands)
            self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (5,), np.float32)
            self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (4 * hands,), np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return self.env.reset(seed=seed), {}

        def step(self, action):
            return self.env.step(action)

    return SlabGym


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    class Progress(BaseCallback):
        """Print how recent episodes ended, and keep the best policy so far on disk."""

        def _on_training_start(self):
            self.recent, self.best, self.next_report = [], -1.0, 0

        def _on_step(self):
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    self.recent.append(info["outcome"])
            if self.num_timesteps >= self.next_report and len(self.recent) >= 100:
                window = self.recent[-400:]
                rate = float(np.mean([o in SUCCESS for o in window]))
                counts = Counter(window)
                print(f"steps {self.num_timesteps:8d}   success {100 * rate:5.1f}%   "
                      + "  ".join(f"{name}: {100 * counts[name] / len(window):.0f}%" for name in (*REWARD, "on top")), flush=True)
                if rate > self.best:
                    self.best = rate
                    self.model.save(args.out / "best")
                self.model.save(args.out / "latest")
                self.next_report = self.num_timesteps + args.report
            return True

    args.out.mkdir(parents=True, exist_ok=True)
    vector = make_vec_env(make_gym(args.stance, args.hands), n_envs=args.workers, seed=args.seed, vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", vector, n_steps=max(16, 2048 // args.workers), batch_size=256, gamma=0.95, ent_coef=0.003,
                policy_kwargs={"net_arch": [128, 128]}, seed=args.seed, device="cpu", verbose=0)
    model.learn(total_timesteps=args.steps, callback=Progress())
    model.save(args.out / "latest")
    print(f"policies saved in {args.out}: best.zip (highest success rate seen) and latest.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("demo", "evaluate", "train", "act"))
    parser.add_argument("--stance", choices=("front", "any"), default="front", help="Where the hand may go")
    parser.add_argument("--policy", help="A trained policy (.zip) to use instead of the planner")
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--case", default="any", help="Kind of start: diagonal, toward, away, along, any of the four "
                        "(any), or several joined by commas, e.g. toward,diagonal,along")
    parser.add_argument("--no-drags", action="store_true", help="Push-only: a sweep that starts on top of the slab does nothing")
    parser.add_argument("--slab", choices=("bends", "mix", "legacy", "rigid", "coupled-strips", "biaxial", "biaxial-firm"), default="bends",
                        help="Slab model: bends or mix (slab_model.py), or one of sim/flexible_slab.py's (rigid = legacy)")
    parser.add_argument("--filled-tray", action="store_true", help="The second tray holds a seated slab; use with --case seam")
    parser.add_argument("--horizon", type=int, default=10, help="Sweeps per episode")
    parser.add_argument("--ends", metavar="OUTCOMES", help="Outcomes that end an episode, joined by commas, e.g. seated,off: the "
                        "episode then goes on after the far edge has dropped in (default: every outcome but 'on top')")
    parser.add_argument("--hands", type=int, choices=(1, 2), default=1, help="Hands per sweep for the random and planner "
                        "baselines and for training; a policy brings its own (4 or 8 outputs)")
    parser.add_argument("--stop-tolerance", metavar="ALONG_CM,YAW_DEG,ACROSS_LOW_CM,ACROSS_HIGH_CM",
                        help="The stop rule's limits for this run instead of slab_policy's (1,2,-2.5,0.5)")
    parser.add_argument("--confidence", type=float, default=0.5, help="act: how good the pose is, for six-input policies")
    parser.add_argument("--candidates", type=int, default=16, help="Sweeps the planner tries per decision")
    parser.add_argument("--sample", action="store_true", help="Policy: draw each sweep from its distribution instead of "
                        "taking the most likely one, so it does not repeat a sweep that did nothing")
    parser.add_argument("--policy-only", action="store_true", help="evaluate: skip the random and planner baselines")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400_000, help="train: environment steps")
    parser.add_argument("--report", type=int, default=10_000, help="train: steps between progress lines")
    parser.add_argument("--out", type=Path, default=Path("runs/slab_ppo"), help="train: folder for the policies")
    parser.add_argument("--along-cm", type=float, help="act: slab centre minus cavity centre, along the tray")
    parser.add_argument("--across-cm", type=float, help="act: the same across the tray, away from the robot is +")
    parser.add_argument("--yaw-deg", type=float, help="act: slab angle, anticlockwise seen from above")
    parser.add_argument("--sweeps-left", type=float, default=1.0, help="act: share of the sweep budget left, 0 to 1")
    args = parser.parse_args()
    unknown = [kind for kind in args.case.split(",") if kind not in (*KINDS, "any", "seam")]
    if unknown or ("any" in args.case and args.case != "any"):
        parser.error(f"--case {args.case}: use any, or kinds out of {', '.join(KINDS)} joined by commas")
    if args.stop_tolerance:                                       # before any worker starts, so that all of them see it
        along, yaw, low, high = (float(value) for value in args.stop_tolerance.split(","))
        slab_policy.READY_ALONG, slab_policy.READY_YAW, slab_policy.READY_ACROSS = along / 100, np.radians(yaw), (low / 100, high / 100)

    if args.command == "train":
        train(args)
        return 0

    if args.command == "act":
        if None in (args.along_cm, args.across_cm, args.yaw_deg) or not args.policy:
            parser.error("act needs --policy, --along-cm, --across-cm and --yaw-deg")
        choice = decide(load_policy(args.policy), args.along_cm / 100, args.across_cm / 100, np.radians(args.yaw_deg),
                        args.sweeps_left, args.stance, args.sample, args.confidence)
        if choice["press"]:
            print("the slab is lined up: stop sweeping and press")
        for side, sweep in zip(("left hand: ", "right hand: "), choice["sweeps"]) if "sweeps" in choice else (("", choice),):
            told = describe_sweep(sweep["x"], sweep["y"], sweep["height_above_rim"], sweep["heading"], sweep["length"], sweep["on_top"])
            print(side + (told if sweep.get("acts", True) else "holds on top" if sweep["on_top"] else "stays up"))
        print(json.dumps(choice))
        return 0

    if args.command == "demo":
        model = load_policy(args.policy) if args.policy else None
        camera = "confidence" if model is not None and policy_inputs(model) == 6 else "fixed"
        hands = args.hands if model is None else (1 if policy_outputs(model) == 4 else 2)
        env = SlabEnv(args.stance, drags=not args.no_drags, camera=camera, slab=args.slab, hands=hands, filled_tray=args.filled_tray,
                      ends=args.ends.split(",") if args.ends else None, horizon=args.horizon)
        shown = Seen(model)
        rng = np.random.default_rng(args.seed + 1000)
        obs = env.reset(seed=args.seed, case=args.case)
        print(f"start:    {describe(env)}")
        for number in range(1, env.horizon + 1):
            if model:
                action = model.predict(shown(obs), deterministic=True)[0]
                shown.acted(action)
            else:
                action = look_ahead(env, rng, args.candidates)
            if hands == 2:
                sweeps = (sweeps_from_switch if len(action) == 5 else sweeps_from_action)(action, *env.pose())
                obs, _, terminated, truncated, info = env.step(action)
                told = [f"{side}: " + ("stays up" if role is None else "holds: " + describe_sweep(*sweep) if role == "hold"
                                       else describe_sweep(*sweep)) for side, sweep, role in zip(("left", "right"), sweeps, info["roles"])]
                print(f"sweep {number:2d}: " + "\n          ".join(told) + f"\n          -> {describe(env)}")
                if terminated or truncated:
                    break
                continue
            sweep = sweep_from_action(action, *env.pose(), env.stance)
            obs, _, terminated, truncated, info = env.step(action)
            print(f"sweep {number:2d}: {describe_sweep(*sweep)}{'' if info['valid'] else '  [out of reach, skipped]'}\n"
                  f"          -> {describe(env)}")
            if terminated or truncated:
                break
        return 0 if info["success"] else 1

    from multiprocessing import Pool

    for policy in ([] if args.policy_only else ["random", "planner"]) + ([args.policy] if args.policy else []):
        jobs = [(policy, args.seed + i, args.case, args.candidates, args.stance, args.sample, not args.no_drags, args.slab,
                 args.hands, args.filled_tray, args.ends.split(",") if args.ends else None, args.horizon)
                for i in range(args.episodes)]
        with Pool(args.workers) as pool:
            results = pool.map(episode, jobs)
        counts = Counter(result[0] for result in results)
        good = [result[1] for result in results if result[0] in SUCCESS]
        stops = Counter(result[3][0] if result[3] else "never" for result in results)
        right = [result[3][1] for result in results if result[3] and result[3][0] == "in line"]
        kinds = sorted({result[4] for result in results})
        by_kind = "" if len(kinds) < 2 else "\n          stops in line by kind of start: " + ",  ".join(
            f"{kind} {sum(r[3] is not None and r[3][0] == 'in line' for r in results if r[4] == kind)}/{sum(r[4] == kind for r in results)}"
            for kind in kinds)
        name = policy if policy in ("random", "planner") else "policy"
        # "success" is the far edge in the cavity; "in line" is the pose the robot stops at, dropped in or not.
        print(f"{name:8s}: success {len(good):2d}/{len(results)}"
              + (f" in {np.mean(good):.1f} sweeps" if good else "") + "   |   "
              + ",  ".join(f"{label} {counts[label]}" for label in (*REWARD, "on top") if counts[label]) + "\n"
              + f"          in line by true pose at some point {sum(r[2] for r in results)}/{len(results)}   |   "
              + f"stop rule on the seen pose: stops in line {stops['in line']}"
              + (f" after {np.mean(right):.1f} sweeps" if right else "")
              + f", stops out of line {stops['out of line']}, never stops {stops['never']}" + by_kind
              + f"\n          far edge in, or stopped in line: "
              + f"{sum(r[0] in SUCCESS or (r[3] is not None and r[3][0] == 'in line') for r in results)}/{len(results)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

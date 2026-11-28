"""What a trained slab policy needs outside the simulator.

slab_env.py trains a policy that turns a slab pose into one sweep of a hand. This module holds
the parts of that contract that do not need MuJoCo or the scene: the mock-up's dimensions, where
the hands reach, how an action becomes a sweep, and one-call decisions from a measured pose. The
environment imports them from here, so simulation and robot cannot drift apart.

Frames. Poses and sweeps are in the tray block's frame: x along the trays, y across them, origin
between the two trays. The robot stands at the outer long side of the target tray facing +y, so
+x is to its RIGHT. The slab pose a camera has to deliver is

    along   slab centre minus cavity centre, in x (metres)
    across  the same in y: positive is away from the robot
    yaw     slab angle about the vertical, anticlockwise seen from above (radians, modulo 180 deg)

    from slab_policy import load_policy, decide
    policy = load_policy("runs/slab_ppo/best.zip")
    sweep = decide(policy, along=0.04, across=-0.06, yaw=0.35, sweeps_left=1.0)
"""

import sys
from pathlib import Path

import numpy as np

# The measured mock-up (the same numbers as assets/panels/dimensions.json on derck/generate-mesh).
TRAY = {"outer_length": 1.31, "outer_width": 0.6175, "inner_length": 1.21, "inner_width": 0.5175,
        "cavity_depth": 0.116, "rim_width": 0.05, "tray_centre_offset": 0.33375}
HALF_LENGTH = TRAY["outer_length"] / 2
HALF_BLOCK = TRAY["tray_centre_offset"] + TRAY["outer_width"] / 2       # half the two-tray block, across
SLAB = np.array([TRAY["inner_length"], TRAY["inner_width"]]) / 2         # slab half-length and half-width
DEPTH = TRAY["cavity_depth"]
TARGET = np.array([0.0, -TRAY["tray_centre_offset"]])                    # centre of the cavity to fill
AIM = np.array([0.0, -0.012])            # where to bring the slab's centre: a little towards the robot
MARGIN = 0.12                            # "any" stance: how far beside the slab the hand may come down
SWEEP = 0.25                             # longest sweep, metres
SIDE_HEIGHT, TOP_DEPTH = 0.03, 0.03      # hand underside above the rim for a push; below the slab top for a drag
POSE_SCALE = 0.30                        # metres that map to 1 in the observation

# Where the hands reach from the one front stance, measured with the arm solver and collision
# checker of press.py (middle of the hand as the contact, 12 degree lean, waist twist up to 30
# degrees): two lobes, left and right of the centre line. Sideways from 8 to 42 cm; into the block
# up to 30 cm near the middle, tapering to 10 cm at the far side; close to the centre line only
# beyond 15 cm, because the forearm cannot fold that tightly in front of the body.
FRONT_NEAR, FRONT_FAR, FRONT_STRIP = 0.08, 0.42, 0.10


def wrap(yaw):
    """An angle modulo half a turn: the slab looks the same turned end for end."""
    return (yaw + np.pi / 2) % np.pi - np.pi / 2


def observation(offset, yaw, sweeps_left, confidence=None, history=None, corner_heights=None):
    """The policy's input from a slab pose: offset (m) along and across, yaw (rad), share of sweeps
    left. Policies trained with the camera model take a sixth number, `confidence`: how good the
    pose is, from 1 (about half a centimetre and one degree) down to 0.1 (about 3 cm and 8 degrees).
    Policies from derck/generate-mesh with 12 inputs take `history` instead: (the first four numbers
    of the last action, how far the seen pose moved since the last look in metres, and how far it
    turned in radians); all zeros before the first sweep.
    Optional `corner_heights` adds 4 tray-corner heights above seated `(z_near_L, z_near_R,
    z_far_L, z_far_R)` in metres (normalized by `DEPTH`), giving 9D or 16D (with history)."""
    values = [offset[0] / POSE_SCALE, offset[1] / POSE_SCALE, np.sin(2 * yaw), np.cos(2 * yaw), sweeps_left]
    if confidence is not None:
        values.append(confidence)
    if corner_heights is not None:
        values += [float(z) / DEPTH for z in np.asarray(corner_heights, float).reshape(4)]
    if history is not None:
        last_action, moved, turned = history
        values += [*np.asarray(last_action, float).reshape(4), moved[0] / POSE_SCALE, moved[1] / POSE_SCALE, wrap(float(turned)) / 0.5]
    return np.array(values, dtype=np.float32)


NO_HISTORY = (np.zeros(4), np.zeros(2), 0.0)


def front_span(x):
    """(nearest, farthest) depth into the block a hand reaches at sideways position x, from the
    one front stance; nearest is above farthest where nothing is reachable."""
    side = abs(x)
    if not FRONT_NEAR - 1e-9 <= side <= FRONT_FAR + 1e-9:
        return 1.0, 0.0
    farthest = 0.30 if side <= 0.22 else 0.30 - 0.20 * (side - 0.22) / (FRONT_FAR - 0.22)
    return (0.15 if side < 0.15 else -FRONT_STRIP), farthest


def reachable(stance, x, y):
    """True if a hand can be at (x, y) in the tray block's frame.

    "front": the robot stands centred at the outer long side of the target tray (see FRONT_NEAR).
    "any": within 40 cm of any outer side of the two-tray block; an estimate, not measured.
    """
    if stance == "front":
        nearest, farthest = front_span(x)
        return nearest - 1e-9 <= y + HALF_BLOCK <= farthest + 1e-9
    inside = min(x + HALF_LENGTH, HALF_LENGTH - x, y + HALF_BLOCK, HALF_BLOCK - y)
    return -0.20 <= inside <= 0.40


# What the arms can cover, sweep by sweep. The reach region above was measured point by point, and
# some sweeps that stay inside it still cannot be made over their whole length. tools/sweep_reach.py
# plans the longest sweep with press.plan_sweep from every start on a grid of the front-stance
# action numbers, in every direction, as a push on a side and as a drag on top, and stores the
# length covered: `covered[a0, a1, heading, on_top]` in metres, -1 where the arms cannot get to the
# start at all. Axes: a0 = 13 steps of |a0| from 0 to 1 per lobe, left lobe first and reversed;
# a1 = 9 steps from -1 to 1; heading = 24 steps of 15 degrees from -180.
# A second table of the same layout is for both hands sweeping at once: the first was planned with the
# waist free to turn up to 30 degrees towards the working arm, which two arms cannot both have.
REACH_FILE = Path(__file__).with_name("slab_reach_front.npz")
REACH_FILE_BOTH = Path(__file__).with_name("slab_reach_front_both.npz")
REACH_SHAPE = (26, 9, 24, 2)
SHORTEST = 0.02                          # metres: a hand whose sweep is shorter than this stays up
_reach = {}


def reach_table(both=False):
    """The table of tools/sweep_reach.py for one hand sweeping, or for both at once. None if this
    checkout has no table: then sweeps are only cut to the reach region, and one line on stderr
    says so. Without a both-hands table the one-hand table is used for both, also with a line."""
    if both:
        if "both" not in _reach:
            _reach["both"] = _load_reach(REACH_FILE_BOTH) if REACH_FILE_BOTH.is_file() else None
            if _reach["both"] is None:
                print(f"slab_policy: no {REACH_FILE_BOTH.name} here: two-hand sweeps are cut with the one-hand table, "
                      "which allows a waist twist they cannot have", file=sys.stderr)
        if _reach["both"] is not None:
            return _reach["both"]
    if "covered" not in _reach:
        _reach["covered"] = _load_reach(REACH_FILE) if REACH_FILE.is_file() else None
        if _reach["covered"] is None:
            print(f"slab_policy: no {REACH_FILE.name} here: sweeps are not cut to what the arms can cover", file=sys.stderr)
    return _reach["covered"]


def _load_reach(path):
    if True:
        if True:
            REACH_FILE = path
            data = np.load(REACH_FILE)
            covered, side = np.asarray(data["covered"], float), np.linspace(0, 1, 13)
            problems = [name for name, good in (
                ("covered", covered.shape == REACH_SHAPE),
                ("a0", np.allclose(data["a0"], np.concatenate([-side[::-1], side]), atol=1e-6)),
                ("a1", np.allclose(data["a1"], np.linspace(-1, 1, 9))),
                ("headings", np.allclose(data["headings"], np.linspace(-np.pi, np.pi, 24, endpoint=False))),
                ("sweep", abs(float(data["sweep"]) - SWEEP) < 1e-9)) if not good]
            if problems:
                raise ValueError(f"{REACH_FILE.name} does not have the layout slab_policy.py expects: {', '.join(problems)}")
            return covered


def _around(position, count, wrap=False):
    """Indices of the grid points at and around `position`, which is given in grid steps."""
    position = np.round(position, 9)
    low, high = np.floor(position).astype(int), np.ceil(position).astype(int)
    if wrap:
        return low % count, high % count
    return np.clip(low, 0, count - 1), np.clip(high, 0, count - 1)


def sweep_limit(a0, a1, heading, on_top, both=False):
    """The longest sweep the arms can make from the front-stance start that the action numbers
    a0 and a1 pick, along `heading` (radians, tray block's frame), as a drag on top (on_top) or
    as a push on a side. Metres; 0 where the arms cannot get to that start. Works on arrays.
    `both`: for a sweep made while the other hand sweeps too (reach_table(both=True)).

    The value is the smallest among the grid points around the query, so it never promises more
    than was planned. Without a table it is SWEEP: no cut.
    """
    a0, a1, heading, on_top = np.broadcast_arrays(np.asarray(a0, float), np.asarray(a1, float),
                                                  np.asarray(heading, float), np.asarray(on_top, bool))
    covered = reach_table(both)
    if covered is None:
        limit = np.full(a0.shape, SWEEP)
    else:
        steps = _around(np.clip(np.abs(a0), 0, 1) * 12, 13)
        rows = [np.where(a0 >= 0, 13 + step, 12 - step) for step in steps]     # a0 >= 0 is the right-hand lobe
        columns = _around((np.clip(a1, -1, 1) + 1) * 4, 9)
        turns = _around(((heading + np.pi) % (2 * np.pi)) / (2 * np.pi / 24), 24, wrap=True)
        kind = on_top.astype(int)
        limit = np.minimum.reduce([covered[row, column, turn, kind] for row in rows for column in columns for turn in turns])
        limit = np.maximum(limit, 0.0)
    return float(limit) if limit.ndim == 0 else limit


def sweep_from_action(action, offset, yaw, stance="front", arms=True, both=False):
    """Turn a policy action into a sweep in the tray block's frame, given the slab pose.

    Returns (x, y, height above the rim, heading, length, on_top).

    "front": the first two numbers pick a point inside the reach region (the sign of the first
    picks the left or right hand's lobe) and the last two a move in the tray's frame, cut short
    where it would leave the region and, with `arms`, to what the arms can cover (sweep_limit).
    "any": the first two numbers pick a point in the slab's frame, out to MARGIN beyond its edges,
    and the last two a move in the slab's frame; such a sweep may turn out to be out of reach.
    """
    action = np.clip(np.asarray(action, float), -1, 1)
    offset = np.asarray(offset, float)
    move = action[2:] * SWEEP / max(1.0, np.linalg.norm(action[2:]))
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    if stance == "front":
        x = (1 if action[0] >= 0 else -1) * (FRONT_NEAR + abs(action[0]) * (FRONT_FAR - FRONT_NEAR))
        nearest, farthest = front_span(x)
        start = np.array([x, nearest + (action[1] + 1) / 2 * (farthest - nearest) - HALF_BLOCK])
        share = 0.0
        for step in np.linspace(0.04, 1, 25):                    # follow the move while it stays in reach
            if not reachable(stance, *(start + step * move)):
                break
            share = step
        move = share * move
    else:
        start = TARGET + offset + rotation @ (action[:2] * (SLAB + MARGIN))
        move = rotation @ move
    on_top = bool(np.all(np.abs(rotation.T @ (start - TARGET - offset)) <= SLAB))
    height = DEPTH - TOP_DEPTH if on_top else SIDE_HEIGHT
    heading, length = float(np.arctan2(move[1], move[0])), float(np.linalg.norm(move))
    if stance == "front" and arms and length > 0:
        length = min(length, sweep_limit(action[0], action[1], heading, on_top, both))
    return float(start[0]), float(start[1]), height, heading, length, on_top


def sweeps_from_action(action, offset, yaw, arms=True):
    """Turn a two-hand action into two sweeps, the left hand's first; each is what
    sweep_from_action returns. Front stance only.

    The action is 8 numbers: four for the left hand, then four for the right. Per hand the first
    picks how far out from the centre line it comes down (-1: 8 cm, +1: 42 cm, always on its own
    side), the second how deep into the block, the last two the move, exactly as for one hand.
    A hand whose sweep comes out shorter than SHORTEST stays up. Both hands come down together and
    move at the same speed; the one with the shorter sweep holds at its end until the other is done.
    """
    action = np.clip(np.asarray(action, float), -1, 1)
    sweeps = []
    for side, part in ((-1, action[:4]), (1, action[4:])):
        out = (part[0] + 1) / 2
        first = out if side > 0 else -max(out, 1e-12)             # never +0.0, which would mean the right hand's lobe
        sweeps.append(sweep_from_action([first, part[1], part[2], part[3]], offset, yaw, "front", arms, both=True))
    return sweeps


# When sweeping stops and pressing begins. The robot, slab_env.py and slab_mjlab.py all read these.
# They are what the finishing press can seat: with the full G1 in the scene (notes/press_in.md on
# gemini/press-in) it seated 42 of 42 slabs within 1.0 cm along the tray and none from 1.4 cm, where
# one end stays on the end rail, out of the arms' reach. The looser limits used before (2 cm, 3
# degrees, -4 cm) let the robot stop where the press then failed.
READY_ALONG = 0.010                      # metres along the tray, either way
READY_YAW = np.radians(2)                # either way
READY_ACROSS = (-0.025, 0.005)           # metres: from 2.5 cm towards the robot to half a centimetre beyond


def ready_to_press(offset, yaw):
    """True when sweeping should stop and pressing begin: the slab is lined up along the tray,
    square, and at most a little towards the robot (READY_ALONG, READY_YAW, READY_ACROSS)."""
    return bool(abs(offset[0]) <= READY_ALONG and abs(wrap(yaw)) <= READY_YAW
                and READY_ACROSS[0] <= offset[1] <= READY_ACROSS[1])


class ArrayPolicy:
    """A policy stored as plain arrays and run with numpy alone: the .npz that slab_mjlab.py
    exports from its GPU training (layers, w0, b0, w1, ...; ELU between layers).

    It answers predict() like a Stable-Baselines3 model. Asked for a sampled action it adds
    Gaussian noise to the network's output: with the spread stored in the file under `std` if
    there is one, otherwise with `noise`, a stand-in for the spread the training used.
    """

    def __init__(self, path, noise=0.3):
        data = np.load(path)
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(int(data["layers"]))]
        self.inputs, self.outputs = int(self.layers[0][0].shape[1]), int(self.layers[-1][0].shape[0])
        self.std = np.asarray(data["std"], float) if "std" in data.files else np.full(len(self.layers[-1][1]), noise)
        self.rng = np.random.default_rng()

    def predict(self, observation, deterministic=True):
        h = np.asarray(observation, dtype=np.float32)
        for i, (weight, bias) in enumerate(self.layers):
            h = h @ weight.T + bias
            if i < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        if not deterministic:
            h = h + self.rng.normal(0, self.std, h.shape)
        return h, None


def load_policy(path):
    """A policy from a file: .npz is an ArrayPolicy (numpy only), anything else a Stable-Baselines3 PPO."""
    if str(path).endswith(".npz"):
        return ArrayPolicy(path)
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def policy_inputs(policy):
    """How many numbers a policy takes: 5, or 6 for one trained with the camera model (confidence last)."""
    return int(policy.inputs) if hasattr(policy, "inputs") else int(policy.observation_space.shape[0])


policy_obs_dim = policy_inputs            # the name viz/ and sim/level_b_eval.py use


def sweeps_from_switch(action, offset, yaw, arms=True):
    """The two-hand layout of derck/generate-mesh: one hand's four numbers and a fifth that, above
    zero, brings the other hand down too, mirrored across the centre line at (-x, y), making the
    same move. Returns the two sweeps, the left hand's first, as sweeps_from_action does; a hand
    that takes no part has length 0. With both hands the shorter of their two lengths is used."""
    action = np.clip(np.asarray(action, float), -1, 1)
    both = len(action) >= 5 and action[4] > 0
    first = sweep_from_action(action[:4], offset, yaw, "front", arms, both=both)
    mirrored = -action[0] if action[0] > 0 else (abs(action[0]) if action[0] < 0 else -1e-12)
    if both:
        other = sweep_from_action([mirrored, *action[1:4]], offset, yaw, "front", arms, both=True)
        length = min(first[4], other[4])
        first, other = (*first[:4], length, first[5]), (*other[:4], length, other[5])
    else:
        other = (-first[0], first[1], SIDE_HEIGHT, first[3], 0.0, False)
    return [first, other] if first[0] < 0 else [other, first]


def policy_outputs(policy):
    """How many numbers a policy gives: 4 for one hand per sweep, 8 for both hands at once, 5 for
    one hand plus a switch for the mirrored other hand (sweeps_from_switch)."""
    return int(policy.outputs) if hasattr(policy, "outputs") else int(policy.action_space.shape[0])


def decide(policy, along, across, yaw, sweeps_left=1.0, stance="front", sample=False, confidence=0.5, history=None,
           max_length=None, corner_heights=None):
    """One decision from a measured slab pose. Returns a dict: the sweep in the tray block's
    frame, whether it is a drag on top or a push on the side, and whether pressing should start
    instead (`press`: the pose already satisfies ready_to_press).

    A two-hand policy (8 outputs, or 5 with the fifth above zero) gives "sweeps" instead: a
    list of two such dicts, the left hand's first, each with "acts" (False: that hand stays up).
    "action" is the policy's raw answer; a 12- or 16-input policy wants its first four numbers back as
    part of `history` at the next call (see observation()).

    `confidence` is only used by policies that take six numbers; `corner_heights` (4 heights in m:
    near_L, near_R, far_L, far_R) is used by 9- or 16-input 3D-aware policies."""
    offset, yaw = np.array([along, across], float), wrap(yaw)
    inputs = policy_inputs(policy)
    seen = observation(
        offset, yaw, sweeps_left,
        confidence if inputs == 6 else None,
        (history or NO_HISTORY) if inputs in (12, 16) else None,
        (corner_heights if corner_heights is not None else np.zeros(4)) if inputs in (9, 16) else None,
    )
    action = np.asarray(policy.predict(seen, deterministic=not sample)[0], float)
    names = ("x", "y", "height_above_rim", "heading", "length", "on_top")
    outputs = policy_outputs(policy)
    if outputs in (12, 14):
        a = np.clip(action, -1.0, 1.0)
        stride = 7 if outputs == 14 else 6
        pair_2d = sweeps_from_action(np.concatenate([a[0:4], a[stride:stride + 4]]), offset, yaw)
        sweeps = []
        for h, sweep in enumerate(pair_2d):
            d = dict(zip(names, sweep))
            z0 = -0.02 + 0.5 * (float(a[stride * h + 4]) + 1.0) * 0.14
            z1 = -0.02 + 0.5 * (float(a[stride * h + 5]) + 1.0) * 0.14
            d["height_above_rim"] = float(np.clip(z0, 0.01, DEPTH + 0.04))
            d["z_start"] = z0
            d["z_end"] = z1
            if outputs == 14:
                d["grip"] = float(np.clip(0.5 * (float(a[stride * h + 6]) + 1.0), 0.0, 1.0))
            if max_length is not None:
                d["length"] = min(float(d["length"]), float(max_length))
            d["acts"] = (d["length"] >= SHORTEST) or (abs(z1 - z0) >= SHORTEST)
            sweeps.append(d)
        return {"sweeps": sweeps, "press": ready_to_press(offset, yaw), "action": action.tolist()}
    if outputs == 8 or (outputs == 5 and action[4] > 0):
        pair = sweeps_from_action(action, offset, yaw) if outputs == 8 else sweeps_from_switch(action, offset, yaw)
        sweeps = []
        for sweep in pair:
            d = dict(zip(names, sweep))
            if max_length is not None:
                d["length"] = min(float(d["length"]), float(max_length))
            d["acts"] = d["length"] >= SHORTEST
            sweeps.append(d)
        flat = {}
        if outputs == 5:                      # for callers that plan a mirrored sweep from one hand's numbers
            flat = {**dict(zip(names, sweep_from_action(action[:4], offset, yaw, stance, both=True))), "bimanual": True}
            flat["length"] = sweeps[0]["length"]
        return {**flat, "sweeps": sweeps, "press": ready_to_press(offset, yaw), "action": action.tolist()}
    out = dict(zip(names, sweep_from_action(action[:4], offset, yaw, stance)))
    if max_length is not None:
        out["length"] = min(float(out["length"]), float(max_length))
    return {**out, "bimanual": False, "press": ready_to_press(offset, yaw), "action": action.tolist()}


if __name__ == "__main__":
    # python slab_policy.py pose ALONG_CM ACROSS_CM YAW_DEG [FILE]: write a slab pose the way vision would,
    # for trying the deployment policy by hand.
    import json
    import sys
    import time
    from pathlib import Path

    if len(sys.argv) < 5 or sys.argv[1] != "pose":
        sys.exit("usage: python slab_policy.py pose ALONG_CM ACROSS_CM YAW_DEG [FILE]")
    target = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(__file__).resolve().parent / "deployment/logs/slab_pose.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    pose = {"along_cm": float(sys.argv[2]), "across_cm": float(sys.argv[3]), "yaw_deg": float(sys.argv[4]), "t": time.time()}
    target.write_text(json.dumps(pose))
    print(f"wrote {pose} to {target}")
    print("ready to press" if ready_to_press(np.array([pose["along_cm"], pose["across_cm"]]) / 100, np.radians(pose["yaw_deg"]))
          else "not yet ready to press")

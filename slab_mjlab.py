"""slab_env.py batched on the GPU: thousands of copies of the slab scene in MuJoCo Warp (mjlab), PPO from RSL-RL.

The scene, the sweeps, the randomisation, the observation and the reward are slab_env.py's: this
file imports them (and slab_policy.py's reach and action mapping) rather than restating them, and
only re-implements in torch what has to run over many worlds at once.

    python slab_mjlab.py check                       same starts and sweeps here and in slab_env.py
    python slab_mjlab.py speed --envs 4096           sweeps per second
    python slab_mjlab.py train --envs 4096 --iterations 400
    python slab_mjlab.py evaluate --checkpoint runs/slab_mjlab/<run>/model_300.pt
    python slab_mjlab.py export --checkpoint runs/slab_mjlab/<run>/model_300.pt     -> model_300.npz
    python slab_mjlab.py cpu-evaluate --policy runs/slab_mjlab/<run>/model_300.npz  (CPU slab_env.py)

The exported .npz runs with numpy alone (NumpyPolicy, with the predict() of a Stable-Baselines3
model), so the deployment side needs neither torch nor mjlab.

Needs mjlab (MuJoCo 4.0.1, MuJoCo Warp, RSL-RL) and, like slab_env.py, Derck's sim/ package on the
path. Measured on one Snellius H100 (2026-11-28): about 1.05 million physics steps per second from
4096 worlds on, so about 500 sweeps per second. The CPU version did about 225 per second on a full
192-core node.

Where this differs from slab_env.py:
  - All worlds step until the longest sweep in the batch is over, but a world whose sweep and 0.5 s
    rest are over is held at that state, so it ends where slab_env.py would stop simulating.
  - Starts come from a pool settled at startup, sampled as SlabEnv.reset samples them and kept only
    if the slab ended up "on top". Each start keeps the physics it settled under.
  - The critic sees the true slab pose; the actor sees it with camera noise (slab_env.NOISE).
"""

import argparse
import inspect
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

import slab_env as se
import slab_policy as sp

OUTCOMES = ("on top", "seated", "near edge up", "in, one end up", "far edge up", "off")
CASES = ("diagonal", "toward", "away", "along")
PARK_XY = (0.0, -1.2)


# ---- slab_policy.py's geometry, over a batch (float64 so it matches the numpy version exactly)
def wrap(yaw):
    return torch.remainder(yaw + math.pi / 2, math.pi) - math.pi / 2


def front_span(x):
    side = x.abs()
    ok = (side >= sp.FRONT_NEAR - 1e-9) & (side <= sp.FRONT_FAR + 1e-9)
    farthest = torch.where(side <= 0.22, torch.full_like(side, 0.30), 0.30 - 0.20 * (side - 0.22) / (sp.FRONT_FAR - 0.22))
    nearest = torch.where(side < 0.15, torch.full_like(side, 0.15), torch.full_like(side, -sp.FRONT_STRIP))
    return torch.where(ok, nearest, torch.ones_like(side)), torch.where(ok, farthest, torch.zeros_like(side))


def reachable(stance, x, y):
    if stance == "front":
        nearest, farthest = front_span(x)
        depth = y + sp.HALF_BLOCK
        return (nearest - 1e-9 <= depth) & (depth <= farthest + 1e-9)
    inside = torch.minimum(torch.minimum(x + sp.HALF_LENGTH, sp.HALF_LENGTH - x),
                           torch.minimum(y + sp.HALF_BLOCK, sp.HALF_BLOCK - y))
    return (inside >= -0.20) & (inside <= 0.40)


def sweep_from_action(action, offset, yaw, stance="front", x=None):
    """slab_policy.sweep_from_action for (n, 4) actions: returns x, y, height, heading, length, on_top.
    x: the start's sideways position, given instead of taken from action[:, 0] (two hands)."""
    a = action.clamp(-1, 1)
    move = a[:, 2:] * sp.SWEEP / a[:, 2:].norm(dim=1, keepdim=True).clamp(min=1.0)
    c, s = torch.cos(yaw), torch.sin(yaw)
    rotate = lambda v: torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1)
    unrotate = lambda v: torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], 1)
    target = torch.as_tensor(sp.TARGET, dtype=a.dtype, device=a.device)
    slab = torch.as_tensor(sp.SLAB, dtype=a.dtype, device=a.device)
    if stance == "front":
        if x is None:
            x = torch.where(a[:, 0] >= 0, 1.0, -1.0) * (sp.FRONT_NEAR + a[:, 0].abs() * (sp.FRONT_FAR - sp.FRONT_NEAR))
        nearest, farthest = front_span(x)
        start = torch.stack([x, nearest + (a[:, 1] + 1) / 2 * (farthest - nearest) - sp.HALF_BLOCK], 1)
        steps = torch.linspace(0.04, 1, 25, dtype=a.dtype, device=a.device)
        points = start[:, None, :] + steps[None, :, None] * move[:, None, :]
        inside = reachable(stance, points[..., 0], points[..., 1]).to(a.dtype).cumprod(1)   # until it first leaves
        move = move * (inside * steps).max(1).values[:, None]
    else:
        start = target + offset + rotate(a[:, :2] * (slab + sp.MARGIN))
        move = rotate(move)
    on_top = (unrotate(start - target - offset).abs() <= slab).all(1)
    height = torch.where(on_top, sp.DEPTH - sp.TOP_DEPTH, sp.SIDE_HEIGHT)
    return start[:, 0], start[:, 1], height, torch.atan2(move[:, 1], move[:, 0]), move.norm(dim=1), on_top


class SlabBatch:
    """slab_env.SlabEnv over `num_envs` worlds, behind RSL-RL's VecEnv interface."""

    def __init__(self, num_envs=4096, device="cuda:0", stance="front", horizon=10, noise=True, rim_height=0.798,
                 seed=0, pool_size=None, nconmax=256, njmax=1800, solver=None, arm_cut=True, cases=None,
                 drags=True, noise_model="fixed", stop_rule=False, ranges=None, stop_tolerance=None, hands=1,
                 slab="bends", filled_tray=False, with_history=False, with_corners=False, action_3d=False,
                 action_grip=False, bimanual=False, rewards=None, continue_on=(), grip_turn_reward=False):
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        # slab_env builds the model (with priorities) and its ids; hands=2 adds "hand2", slab="bends"
        # uses slab_model.py's slab that also bends across its width
        # filled_tray: scenario 2 (Derck): the far tray holds an installed batt and starts lie across the
        # seam. bimanual: Derck's 5-number layout, one hand's sweep plus a switch that adds the other
        # hand at (-x, y) making the same move; it needs the second hand block, so hands becomes 2.
        if bimanual:
            hands = 2
        extra = {"filled_tray": True} if filled_tray else {}
        self.cpu = cpu = se.SlabEnv(stance, rim_height, horizon, noise, hands=hands, slab=slab, **extra)
        self.filled_tray, self.with_history, self.with_corners, self.action_3d, self.action_grip, self.bimanual = (
            filled_tray, with_history, bool(with_corners), bool(action_3d), bool(action_grip), bimanual
        )
        self.grip_turn_reward = bool(grip_turn_reward)
        if filled_tray:
            nconmax, njmax = max(nconmax, 512), max(njmax, 2200)
        model = cpu.model
        self.num_envs, self.num_actions, self.max_episode_length = num_envs, 4, horizon
        self.device, self.stance, self.horizon, self.noise = torch.device(device), stance, horizon, noise
        # arm_cut: cut each sweep where the robot's arm planner stops (slab_policy.sweep_limit, from the
        # table tools/sweep_reach.py makes), as slab_env, sweep_check and the robot do
        self.arm_cut = arm_cut and hasattr(sp, "sweep_limit") and sp.reach_table() is not None
        if arm_cut and not self.arm_cut:
            print("slab_mjlab: no arm reach table in slab_policy, sweeps are not cut to the arms", file=sys.stderr)
        # cases: start kinds to draw from (default all of CASES). drags=False: a sweep that starts on
        # the slab's top does nothing (push-only ablation). noise_model "confidence": each episode
        # draws its own camera error (a fixed bias plus per-sweep jitter) and the actor gets a 6th
        # input saying how good the pose is. stop_rule: an episode also ends when
        # slab_policy.ready_to_press holds for the pose the actor sees, as the robot decides to stop.
        self.cases = tuple(cases or (("seam",) if filled_tray else CASES))
        # ranges: overrides of slab_env.RANGES, e.g. {"timber_friction": (0.6, 1.4)}.
        # stop_tolerance: (along m, yaw rad, across low m, across high m) for the stop rule and for
        # "lined up"; default slab_policy.ready_to_press's (0.02, 3 deg, -0.04, 0.005).
        self.ranges = dict(se.RANGES) | dict(ranges or {})
        self.stop_tolerance = tuple(stop_tolerance or (0.02, math.radians(3), -0.04, 0.005))
        self.drags, self.noise_model, self.stop_rule = drags, noise_model, stop_rule
        if noise_model not in ("fixed", "confidence"):
            raise SystemExit(f"noise_model {noise_model!r}: use fixed or confidence")
        self.cfg = {"task": "slab", "stance": stance, "horizon": horizon, "noise": noise, "rim_height": rim_height,
                    "arm_cut": self.arm_cut, "cases": self.cases,
                    "drags": drags, "noise_model": noise_model, "stop_rule": stop_rule,
                    "filled_tray": filled_tray, "with_history": with_history, "with_corners": bool(with_corners),
                    "action_3d": bool(action_3d), "action_grip": bool(action_grip), "bimanual": bimanual,
                    "hands": hands, "slab": slab, "rewards": None,
                    "ranges": self.ranges, "stop_tolerance": self.stop_tolerance}
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        # MujocoCfg.apply overwrites these options with its own defaults, so start from slab_env's
        # model (cone, impratio, solver tolerances): a change there then reaches the GPU too.
        # noslip_iterations is not a MujocoCfg field and passes through from the model unchanged.
        # solver: overrides, e.g. {"iterations": 20, "tolerance": 1e-5}; float32 never reaches 1e-8.
        opt = model.opt
        names = lambda enum, value: next(k.split("_", 1)[1].lower() for k, v in enum.__members__.items() if v == value)
        options = {"timestep": opt.timestep, "integrator": "implicitfast", "impratio": float(opt.impratio),
                   "cone": names(mujoco.mjtCone, opt.cone), "solver": names(mujoco.mjtSolver, opt.solver),
                   "iterations": int(opt.iterations), "tolerance": float(opt.tolerance),
                   "ls_iterations": int(opt.ls_iterations), "ls_tolerance": float(opt.ls_tolerance),
                   "ccd_iterations": int(opt.ccd_iterations), "gravity": tuple(float(g) for g in opt.gravity)}
        options.update(solver or {})
        self.cfg["mujoco"] = options | {"noslip_iterations": int(opt.noslip_iterations)}
        sim_cfg_kwargs = {"nconmax": nconmax, "njmax": njmax, "mujoco": MujocoCfg(**options)}
        if "graph_conditional" in inspect.signature(SimulationCfg.__init__).parameters:
            sim_cfg_kwargs["graph_conditional"] = True
        self.sim = Simulation(num_envs, SimulationCfg(**sim_cfg_kwargs), model=model, device=device)
        fields = ("geom_friction", "body_mass", "body_inertia", "jnt_stiffness", "actuator_forcerange")
        self.sim.expand_model_fields(fields + (("pair_friction",) if model.npair else ()))
        ids = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=self.device)
        self.slab, self.ends = cpu.slab, cpu.ends
        # folding slabs: each long edge is read off its own edge strip (sections 0, 6, 12), as slab_env.heights
        sides = getattr(cpu, "sides", None)
        self.sides = torch.as_tensor(np.asarray(sides), dtype=torch.long) if sides is not None else None
        self.strip = getattr(cpu, "strip", None)
        self.slab_q = cpu.slab_q
        # One hand block ("hand") or two ("hand", "hand2"), as slab_env built them; ids are (hands, 3).
        names = [h for h in ("hand", "hand2") if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, h) >= 0]
        self.hands = len(names)
        per_hand = (6 if self.action_3d else 4) + (1 if self.action_grip else 0)
        self.num_actions = 5 if bimanual else per_hand * self.hands
        self.base_hand_friction = torch.ones((num_envs, self.hands), dtype=torch.float32, device=self.device)
        self.hand_q = ids([[model.joint(f"{h}_{a}").qposadr[0] for a in "xyz"] for h in names])
        self.hand_v = ids([[model.joint(f"{h}_{a}").dofadr[0] for a in "xyz"] for h in names])
        self.hand_u = ids([[model.actuator(f"{h}_{a}").id for a in "xyz"] for h in names])
        self.hand_geoms = ids([model.geom(h).id for h in names])
        self.tray_geoms, self.hand_geom = ids(cpu.tray_geoms), cpu.hand_geom
        # Derck's scene gives slab-on-tray friction per <pair>, which overrides the geoms' own: the drawn
        # timber friction goes into those pairs too; pairs with the installed batt get batt_friction.
        installed = set(np.asarray(getattr(cpu, "installed_geoms", []), int).tolist())
        tray = set(np.asarray(cpu.tray_geoms, int).tolist())
        on = lambda p, group: model.pair_geom1[p] in group or model.pair_geom2[p] in group
        self.tray_pairs = ids([p for p in range(model.npair) if on(p, tray) and not on(p, installed)])
        self.batt_pairs = ids([p for p in range(model.npair) if on(p, installed)])
        self.installed_geoms = ids(sorted(installed))
        self.slab_bodies, self.pad_joints, self.hinge_joints = ids(cpu.slab_bodies), ids(cpu.pad_joints), ids(cpu.hinge_joints)
        f32 = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.nominal = {key: f32(value) for key, value in cpu.nominal.items()}
        self.top = cpu.park + se.HAND[2]
        self.seated_z, self.on_rails, self.rim = cpu.seated_z, cpu.on_rails, rim_height
        self.chunk = 10 * model.opt.timestep                        # slab_env.py sets the hand's target every 10 steps
        # physics steps per control tick: 10 at slab_env's time step; fewer with a larger --solver timestep=,
        # so a sweep keeps its length in seconds
        self.substeps = max(1, round(self.chunk / float(self.cfg["mujoco"]["timestep"])))
        self.target, self.aim = f32(sp.TARGET), f32(sp.AIM)
        # rewards: overrides of slab_env.REWARD per outcome, e.g. {"near edge up": 1.0} when only a seated
        # slab should count as done
        self.rewards = dict(se.REWARD) | dict(rewards or {})
        self.cfg["rewards"] = self.rewards
        # continue_on: outcomes that do not end the episode (e.g. "near edge up" when the goal is a seated
        # slab: the policy can still push it in). They earn nothing while the slab is in them.
        unknown = set(continue_on) - set(OUTCOMES)
        if unknown:
            raise SystemExit(f"continue_on: unknown outcomes {sorted(unknown)}; known: {OUTCOMES}")
        self.cfg["continue_on"] = tuple(continue_on)
        self.goes_on = torch.tensor([name in continue_on for name in OUTCOMES], device=self.device)
        self.reward_of = f32([0.0] + [self.rewards.get(name, 0.0) for name in OUTCOMES[1:]])
        self.reward_of = torch.where(self.goes_on, 0.0, self.reward_of)
        self.success_of = torch.tensor([name in se.SUCCESS for name in OUTCOMES], device=self.device)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        zeros = lambda *shape: torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.quality, self.bias_offset, self.bias_yaw = zeros(num_envs), zeros(num_envs, 2), zeros(num_envs)
        self.seen_offset, self.seen_yaw = zeros(num_envs, 2), zeros(num_envs)
        self.last_action, self.moved_true, self.moved_seen = zeros(num_envs, 4), zeros(num_envs, 3), zeros(num_envs, 3)
        self._fill_pool(pool_size or max(4096, 2 * num_envs))
        self._reset(torch.arange(num_envs, device=self.device))

    # ---- state
    def _pose(self):
        """(offset (n, 2), yaw (n,)) of the slab relative to the cavity, as SlabEnv.pose."""
        xpos, xmat = self.sim.data.xpos, self.sim.data.xmat
        rotation = xmat[:, self.slab].reshape(-1, 3, 3)
        return xpos[:, self.slab, :2] - self.target, wrap(torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0]))

    def _outcome(self):
        """SlabEnv.outcome as an index into OUTCOMES."""
        xpos, xmat = self.sim.data.xpos, self.sim.data.xmat
        rows = []
        if self.sides is not None:
            for left, right in self.sides.tolist():
                a = xpos[:, left] - self.strip / 2 * xmat[:, left].reshape(-1, 3, 3)[:, :, 1]
                b = xpos[:, right] + self.strip / 2 * xmat[:, right].reshape(-1, 3, 3)[:, :, 1]
                first = a[:, 1] <= b[:, 1]                           # the edge nearer the robot first
                near = torch.where(first, a[:, 2], b[:, 2])
                far = torch.where(first, b[:, 2], a[:, 2])
                rows.append(torch.stack([near, far], 1))
        for body in (() if self.sides is not None else (self.ends[0], self.slab, self.ends[1])):
            rotation, centre = xmat[:, body].reshape(-1, 3, 3), xpos[:, body]
            sign = torch.sign(rotation[:, 1, 1])
            across = rotation[:, :, 1] * torch.where(sign == 0, torch.ones_like(sign), sign)[:, None]
            rows.append(torch.stack([centre[:, 2] - sp.SLAB[1] * across[:, 2], centre[:, 2] + sp.SLAB[1] * across[:, 2]], 1))
        edges = torch.stack(rows, 1) - self.seated_z                 # (n, 3 places, near/far)
        near, far = edges[..., 0], edges[..., 1]
        offset, _ = self._pose()
        whole = edges.flatten(1).amax(1)
        place_max = edges.amax(2)                                    # (n, 3)
        code = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        rules = [  # checked in reverse, so the first rule in slab_env.py wins
            (edges[:, 1].mean(1) < -0.15) | (offset[:, 0].abs() > 0.9) | (offset[:, 1].abs() > 0.7),
            whole < 0.02,
            (place_max[:, 1] < 0.02) & ((place_max[:, 0] < 0.02) | (place_max[:, 2] < 0.02)),
            (far.amax(1) < 0.03) & (near.amin(1) > 0.05),
            (near.amax(1) < 0.03) & (far.amin(1) > 0.05),
        ]
        for index, rule in reversed(list(zip((5, 1, 3, 2, 4), rules))):
            code = torch.where(rule, index, code)
        return code

    def _error(self, offset, yaw):
        return (offset - self.aim).norm(dim=1) / 0.10 + yaw.abs() / 0.35

    # Camera model "confidence": per episode a quality u in [0, 1] sets the jitter (0.5 to 3 cm,
    # 1 to 8 degrees per measurement) and the actor's 6th input 1 - 0.9 u; a bias for the whole
    # episode (registration of tray and robot: 8 mm, 1.5 degrees) comes on top and is not reported.
    JITTER = ((0.005, 0.030), (np.radians(1.0), np.radians(8.0)))
    BIAS = (0.008, np.radians(1.5))

    def _draw_camera(self, worlds):
        n = len(worlds)
        randn = lambda *shape: torch.randn(shape, generator=self.gen, device=self.device)
        self.quality[worlds] = torch.rand(n, generator=self.gen, device=self.device)
        self.bias_offset[worlds] = randn(n, 2) * self.BIAS[0]
        self.bias_yaw[worlds] = randn(n) * self.BIAS[1]

    def _observe(self, worlds):
        """Take a new camera measurement of the slab pose in these worlds (self.seen)."""
        offset, yaw = self._pose()
        offset, yaw = offset[worlds], yaw[worlds]
        n = len(worlds)
        randn = lambda *shape: torch.randn(shape, generator=self.gen, device=self.device)
        if self.noise and self.noise_model == "confidence":
            u = self.quality[worlds]
            (p0, p1), (y0, y1) = self.JITTER
            offset = offset + self.bias_offset[worlds] + randn(n, 2) * (p0 + u * (p1 - p0))[:, None]
            yaw = yaw + self.bias_yaw[worlds] + randn(n) * (y0 + u * (y1 - y0))
        elif self.noise:
            offset = offset + randn(n, 2) * se.NOISE[0]
            yaw = yaw + randn(n) * se.NOISE[1]
        self.seen_offset[worlds], self.seen_yaw[worlds] = offset, yaw

    def _lined_up(self, offset, yaw):
        """slab_policy.ready_to_press, with this env's stop_tolerance."""
        along, turn, low, high = self.stop_tolerance
        return (offset[:, 0].abs() <= along) & (wrap(yaw).abs() <= turn) & (offset[:, 1] >= low) & (offset[:, 1] <= high)

    def _ready(self):
        """The stop rule on the pose the actor sees."""
        return self._lined_up(self.seen_offset, self.seen_yaw)

    def _corners(self):
        """(n, 4) normalized corner heights above seated_z: (z_near_L, z_near_R, z_far_L, z_far_R) / DEPTH."""
        xpos, xmat = self.sim.data.xpos, self.sim.data.xmat
        rows = []
        if self.sides is not None:
            for left, right in (self.sides[0].tolist(), self.sides[2].tolist()):
                a = xpos[:, left] - self.strip / 2 * xmat[:, left].reshape(-1, 3, 3)[:, :, 1]
                b = xpos[:, right] + self.strip / 2 * xmat[:, right].reshape(-1, 3, 3)[:, :, 1]
                first = a[:, 1] <= b[:, 1]
                near = torch.where(first, a[:, 2], b[:, 2])
                far = torch.where(first, b[:, 2], a[:, 2])
                rows.append(torch.stack([near, far], 1))
        else:
            for body in (self.ends[0], self.ends[1]):
                rotation, centre = xmat[:, body].reshape(-1, 3, 3), xpos[:, body]
                sign = torch.sign(rotation[:, 1, 1])
                across = rotation[:, :, 1] * torch.where(sign == 0, torch.ones_like(sign), sign)[:, None]
                rows.append(torch.stack([centre[:, 2] - sp.SLAB[1] * across[:, 2], centre[:, 2] + sp.SLAB[1] * across[:, 2]], 1))
        edges = torch.stack(rows, 1) - self.seated_z                 # (n, 2 ends [L, R], 2 [near, far])
        corners = torch.stack([edges[:, 0, 0], edges[:, 1, 0], edges[:, 0, 1], edges[:, 1, 1]], 1)
        return (corners / sp.DEPTH).float()

    def _observations(self):
        offset, yaw = self._pose()
        left = (1 - self.episode_length_buf.float() / self.horizon)[:, None]
        layout = lambda o, y: [o / sp.POSE_SCALE, torch.sin(2 * y)[:, None], torch.cos(2 * y)[:, None], left]
        true, seen = layout(offset, yaw), layout(self.seen_offset, self.seen_yaw)
        if self.noise_model == "confidence":
            confidence = (1 - 0.9 * self.quality)[:, None]
            true, seen = true + [confidence], seen + [confidence]
        if self.with_corners:
            c_true = self._corners()
            if self.noise:
                c_seen = c_true + torch.randn(c_true.shape, generator=self.gen, device=self.device) * (0.005 / sp.DEPTH)
            else:
                c_seen = c_true
            true, seen = true + [c_true], seen + [c_seen]
        if self.with_history:
            true, seen = true + [self.last_action, self.moved_true], seen + [self.last_action, self.moved_seen]
        return TensorDict({"actor": torch.cat(seen, 1), "critic": torch.cat(true, 1)}, batch_size=[self.num_envs])

    # ---- physics per world
    def _draw(self, count):
        return {key: torch.as_tensor(self.rng.uniform(*span, count), dtype=torch.float32, device=self.device)
                for key, span in self.ranges.items()}

    def _apply(self, worlds, drawn):
        m, w = self.sim.model, worlds[:, None]
        m.geom_friction[w, self.tray_geoms[None, :], 0] = drawn["timber_friction"][:, None]
        m.geom_friction[w, self.hand_geoms[None, :], 0] = drawn["hand_friction"][:, None]
        self.base_hand_friction[worlds] = drawn["hand_friction"][:, None]
        if len(self.tray_pairs):
            for k in (0, 1):
                m.pair_friction[w, self.tray_pairs[None, :], k] = drawn["timber_friction"][:, None]
        if "batt_friction" in drawn:
            if len(self.installed_geoms):
                m.geom_friction[w, self.installed_geoms[None, :], 0] = drawn["batt_friction"][:, None]
            if len(self.batt_pairs):
                for k in (0, 1):
                    m.pair_friction[w, self.batt_pairs[None, :], k] = drawn["batt_friction"][:, None]
        m.body_mass[w, self.slab_bodies[None, :]] = self.nominal["mass"][None] * drawn["mass"][:, None]
        m.body_inertia[w, self.slab_bodies[None, :]] = self.nominal["inertia"][None] * drawn["mass"][:, None, None]
        m.jnt_stiffness[w, self.pad_joints[None, :]] = self.nominal["pad"][None] * drawn["pad_stiffness"][:, None]
        m.jnt_stiffness[w, self.hinge_joints[None, :]] = self.nominal["hinge"][None] * drawn["bending"][:, None]
        if "push_force" in drawn:                                    # and its sideways force (x and y)
            for axis in (0, 1):
                xy = self.hand_u[:, axis][None, :]
                m.actuator_forcerange[w, xy, 0] = -drawn["push_force"][:, None]
                m.actuator_forcerange[w, xy, 1] = drawn["push_force"][:, None]
        if "press_force" in drawn:                                   # slab_env draws the hand's downward force too
            z = self.hand_u[:, 2][None, :]
            m.actuator_forcerange[w, z, 0] = -drawn["press_force"][:, None]
            m.actuator_forcerange[w, z, 1] = drawn["press_force"][:, None]

    def _hand_to(self, mask, xyz):
        """Put hands at xyz (n, hands, 3) (and their targets there, at rest) where mask (n or n, hands) is set."""
        data = self.sim.data
        mask = (mask[:, None] if mask.dim() == 1 else mask)[:, :, None]
        xyz = (xyz[:, None, :] if xyz.dim() == 2 else xyz).to(torch.float32)
        for field, columns in ((data.qpos, self.hand_q), (data.ctrl, self.hand_u)):
            field[:, columns] = torch.where(mask, xyz, field[:, columns])
        data.qvel[:, self.hand_v] = torch.where(mask, 0.0, data.qvel[:, self.hand_v])

    # ---- starts
    def _sample_starts(self, count):
        """Slab poses drawn as SlabEnv.reset draws them: (count, 7) free-joint qpos."""
        wide = 1.6 if self.stance != "front" else 1.0
        out = np.zeros((count, 7))
        for i in range(count):
            while True:                                               # as slab_env.reset: redraw starts the robot
                kind, offset, yaw = self._draw_start(wide)            # could not stand in front of
                if self.stance != "front" or not hasattr(se, "overhang") or se.overhang(offset, yaw) <= se.STAND_CLEAR:
                    break
            out[i] = (*(sp.TARGET + offset), self.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        return out

    def _draw_start(self, wide):
        """One start as slab_env.reset draws it: (kind, offset, yaw)."""
        kind = self.rng.choice(self.cases)
        sign = self.rng.choice([-1, 1], size=2)
        offset = np.array([self.rng.uniform(-0.05, 0.05), self.rng.uniform(-0.06, 0.04)])
        yaw = sign[0] * np.radians(self.rng.uniform(0, 6))
        if kind == "seam":                                            # scenario 2: across the seam
            offset[1] = self.rng.uniform(0.18, 0.34)
        elif kind == "diagonal":
            yaw = sign[0] * np.radians(self.rng.uniform(10, 30 * wide))
        elif kind == "toward":
            offset[1] = -self.rng.uniform(0.06, 0.22)
        elif kind == "away":
            offset[1] = self.rng.uniform(0.05, 0.15 * wide)
        else:
            offset[0] = sign[1] * self.rng.uniform(0.06, 0.20 * wide)
        return kind, offset, yaw

    def _fill_pool(self, size):
        """Settle random starts in all worlds at once (500 steps, as SlabEnv.reset) and keep the
        ones that stay on top, with the physics each settled under."""
        data, every = self.sim.data, torch.arange(self.num_envs, device=self.device)
        qpos, qvel, drawn, rounds = [], [], [], 0
        while sum(len(q) for q in qpos) < size:
            rounds += 1
            physics = self._draw(self.num_envs)
            self._apply(every, physics)
            self.sim.reset()
            data.qpos[:, self.slab_q:self.slab_q + 7] = torch.as_tensor(self._sample_starts(self.num_envs),
                                                                       dtype=torch.float32, device=self.device)
            self._hand_to(torch.ones(self.num_envs, dtype=torch.bool, device=self.device), self._park())
            for _ in range(500):
                self.sim.step()
            finite = torch.isfinite(data.qpos).all(1) & torch.isfinite(data.qvel).all(1)
            keep = (self._outcome() == 0) & finite                   # NaN fails every rule, so check it apart
            qpos.append(data.qpos[keep].clone())
            qvel.append(data.qvel[keep].clone())
            drawn.append({key: value[keep] for key, value in physics.items()})
        self.pool_qpos, self.pool_qvel = torch.cat(qpos), torch.cat(qvel)
        self.pool_physics = {key: torch.cat([d[key] for d in drawn]) for key in drawn[0]}
        print(f"start pool: {len(self.pool_qpos)} settled starts in {rounds} round(s) "
              f"({len(self.pool_qpos) / (rounds * self.num_envs):.0%} stayed on top)", flush=True)

    def _park(self, count=None):
        count = count or self.num_envs
        if self.hands == 1:
            spots = [[*PARK_XY, self.top]]
        else:                                                         # left and right of the centre line
            spots = [[PARK_XY[0] - 0.3, PARK_XY[1], self.top], [PARK_XY[0] + 0.3, PARK_XY[1], self.top]]
        return torch.tensor(spots, dtype=torch.float64, device=self.device).expand(count, self.hands, 3)

    def _reset(self, worlds):
        if len(worlds) == 0:
            return
        pick = torch.randint(len(self.pool_qpos), (len(worlds),), generator=self.gen, device=self.device)
        self.sim.reset(worlds)                                       # clears everything, also a blown-up world's
        data = self.sim.data
        data.qpos[worlds] = self.pool_qpos[pick]
        data.qvel[worlds] = self.pool_qvel[pick]
        self._apply(worlds, {key: value[pick] for key, value in self.pool_physics.items()})
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[worlds] = True
        self._hand_to(mask, self._park())
        self.episode_length_buf[worlds] = 0
        self.sim.forward()
        self._draw_camera(worlds)
        self._observe(worlds)
        self.last_action[worlds], self.moved_true[worlds], self.moved_seen[worlds] = 0.0, 0.0, 0.0

    # ---- one sweep in every world
    def _sweep(self, valid, x, y, height, heading, length, height_end=None, grip=None):
        """SlabEnv.sweep in all worlds at once, for (n, hands) tensors; valid says which hands act.
        Acting hands come down together, move at SPEED from the same moment (a shorter sweep holds
        at its end until the longest is done) and lift together. Hands that do not act stay parked."""
        if grip is not None:
            # Continuous grip in [0, 1] per hand: 0 = open glide (0.75x), 1 = curled/hooked grip (1.45x).
            scale = (0.75 + 0.70 * grip.to(torch.float32).clamp(0.0, 1.0))
            self.sim.model.geom_friction[:, self.hand_geoms, 0] = self.base_hand_friction * scale
        ex, ey = x + length * torch.cos(heading), y + length * torch.sin(heading)
        top = torch.full_like(x, self.top)
        low0 = height + se.HAND[2]
        low1 = (height if height_end is None else height_end) + se.HAND[2]
        dist3d = torch.sqrt(length * length + (low1 - low0) * (low1 - low0))
        n1, n3 = int(0.5 / self.chunk), int(0.4 / self.chunk)       # int(), as slab_env.py, so the ticks agree
        own = ((torch.clamp(dist3d / se.SPEED, min=0.05) + 0.2) / self.chunk).floor().long()   # (n, hands)
        acting = valid.any(1)
        n2 = torch.where(valid, own, 0).amax(1)                      # (n,)
        end1, end2 = n1, n1 + n2
        end3 = end2 + n3
        finish = torch.where(acting, end3 + 25, 0)                   # then 250 steps of rest
        total = int(finish.max())
        if total == 0:
            return
        self._hand_to(valid, torch.stack([x, y, top], -1))
        first, last = end2[:, None], end3[:, None]
        phases = (  # (in phase, tick, ticks, start, goal), per world and hand at chunk k
            lambda k: (valid & (k < end1), k, torch.full_like(own, n1),
                       torch.stack([x, y, top], -1), torch.stack([x, y, low0], -1)),
            lambda k: (valid & (k >= end1) & (k < first), k - end1, own,
                       torch.stack([x, y, low0], -1), torch.stack([ex, ey, low1], -1)),
            lambda k: (valid & (k >= first) & (k < last), k - first, torch.full_like(own, n3),
                       torch.stack([ex, ey, low1], -1), torch.stack([ex, ey, top], -1)),
        )
        data = self.sim.data
        ctrl = data.ctrl
        frozen_q, frozen_v = data.qpos.clone(), data.qvel.clone()
        for k in range(total):
            done = finish <= k                                        # sweep and rest over: hold that state,
            if bool(done.any()):                                      # as slab_env.py stops simulating there
                frozen_q = torch.where((finish == k)[:, None], data.qpos, frozen_q)
                frozen_v = torch.where((finish == k)[:, None], data.qvel, frozen_v)
            target = ctrl[:, self.hand_u].to(torch.float64)          # (n, hands, 3)
            kk = torch.full_like(own, k)
            for phase in phases:
                inside, tick, ticks, start, goal = phase(kk)
                blend = torch.clamp((tick + 1).to(torch.float64) / torch.clamp(ticks - 10, min=1), max=1.0)
                target = torch.where(inside[..., None], start + (goal - start) * blend[..., None], target)
            ctrl[:, self.hand_u] = target.to(torch.float32)
            self._hand_to(valid & (last == k), self._park())          # done: park it, the slab rests
            for _ in range(self.substeps):
                self.sim.step()
            if bool(done.any()):
                data.qpos[:] = torch.where(done[:, None], frozen_q, data.qpos)
                data.qvel[:] = torch.where(done[:, None], frozen_v, data.qvel)
        stopped = finish < total                                       # worlds that were held: recompute poses
        if bool(stopped.any()):
            data.qpos[:] = torch.where(stopped[:, None], frozen_q, data.qpos)
            data.qvel[:] = torch.where(stopped[:, None], frozen_v, data.qvel)
            self.sim.forward()

    def _plan(self, actions, offset, yaw):
        """The sweeps for (n, 4 * hands) actions: (valid, x, y, height, heading, length, on_top, asked),
        each (n, hands). One hand: as slab_env.py. Two hands: [l0..l3, r0..r3], each hand in its own
        lobe (h0 = -1 innermost, 8 cm from the centre line; +1 outermost), acting when its cut sweep
        is at least 2 cm long; on the top a hand that does not travel presses there and holds while
        the other hand moves. As slab_env: nothing happens (an invalid step) unless a hand moves."""
        a = actions.to(torch.float64).clamp(-1, 1)
        off, yw = offset.to(torch.float64), yaw.to(torch.float64)
        if self.bimanual:
            return self._plan_mirrored(a, off, yw)
        rows, moving = [], []
        stride = (6 if self.action_3d else 4) + (1 if self.action_grip else 0)
        for h in range(self.hands):
            part = a[:, stride * h:stride * h + 4]
            if self.hands == 1:
                x = None
                table_a0 = part[:, 0]
            else:
                side = -1.0 if h == 0 else 1.0
                share = (part[:, 0] + 1) / 2
                x = side * (sp.FRONT_NEAR + share * (sp.FRONT_FAR - sp.FRONT_NEAR))
                table_a0 = side * share - (1e-9 if side < 0 else 0.0)     # the table's left lobe starts at -0 - 1e-9
            sx, sy, height, heading, length, on_top = sweep_from_action(part, off, yw, self.stance, x=x)
            if self.action_3d:
                z0_rel = -0.02 + 0.5 * (a[:, stride * h + 4] + 1.0) * 0.14   # [-2 cm, +12 cm] above rim
                z1_rel = -0.02 + 0.5 * (a[:, stride * h + 5] + 1.0) * 0.14   # [-2 cm, +12 cm] above rim
                height = self.rim + z0_rel
                height_end = self.rim + z1_rel
                dz_move = (z1_rel - z0_rel).abs()
            else:
                height_end = height
                dz_move = torch.zeros_like(length)
            if self.action_grip:
                grip_idx = stride * h + (6 if self.action_3d else 4)
                grip = 0.5 * (a[:, grip_idx] + 1.0)                          # continuous [0, 1] per hand
            else:
                grip = torch.zeros_like(length)
            valid = reachable(self.stance, sx, sy) & reachable(self.stance, sx + length * torch.cos(heading),
                                                               sy + length * torch.sin(heading))
            asked = length
            if self.arm_cut:                                         # as far as the robot's arm planner gets
                args = (table_a0.cpu().numpy(), part[:, 1].cpu().numpy(), heading.cpu().numpy(), on_top.cpu().numpy())
                try:
                    limit = sp.sweep_limit(*args, both=self.hands > 1)
                except TypeError:                                    # a slab_policy without the two-hand table
                    limit = sp.sweep_limit(*args)
                length = torch.minimum(length, torch.as_tensor(limit, dtype=length.dtype, device=length.device))
            if self.hands == 1:
                if not self.drags:                                   # push-only: a sweep on the top does nothing
                    valid = valid & ~on_top
            else:
                moves = (length >= 0.02) | (self.action_3d & (dz_move >= 0.02))
                holds = on_top & ~moves                              # comes down on the top and presses there
                if not self.drags:
                    moves = moves & ~on_top
                moving.append(valid & moves)
                valid = valid & (moves | holds)
                length = torch.where(length >= 0.02, length, 0.0)
            rows.append((valid, sx, sy, height, height_end, heading, length, on_top, asked, grip))
        out = [torch.stack(column, 1) for column in zip(*rows)]
        if moving:                                                   # holds count only beside a moving hand
            out[0] = out[0] & torch.stack(moving, 1).any(1, keepdim=True)
        return tuple(out)

    def _limit(self, a0, a1, heading, on_top, both):
        args = (a0.cpu().numpy(), a1.cpu().numpy(), heading.cpu().numpy(), on_top.cpu().numpy())
        try:
            limit = sp.sweep_limit(*args, both=both)
        except TypeError:                                            # a slab_policy without the two-hand table
            limit = sp.sweep_limit(*args)
        return torch.as_tensor(limit, dtype=torch.float64, device=self.device)

    def _plan_mirrored(self, a, off, yw):
        """Derck's 5-number layout: the first four as one hand; if the fifth is above 0 the other hand
        comes down at (-x, y) and makes the same move. Both then get the shorter of the two cut
        lengths (slab_policy.sweeps_from_switch); each hand has its own on_top and height."""
        two = a[:, 4] > 0
        part = a[:, :4]
        x0, y0, h0, heading, length0, top0 = sweep_from_action(part, off, yw, self.stance)
        x1, y1, h1, _, length1, top1 = sweep_from_action(part, off, yw, self.stance, x=-x0)
        reach = lambda x, y, length: reachable(self.stance, x, y) & reachable(
            self.stance, x + length * torch.cos(heading), y + length * torch.sin(heading))
        valid0, valid1 = reach(x0, y0, length0), reach(x1, y1, length1)
        asked = torch.where(two, torch.minimum(length0, length1), length0)
        length = asked
        if self.arm_cut:
            mirror = torch.where(part[:, 0] >= 0, -part[:, 0] - 1e-9, -part[:, 0])   # the other lobe, -0 on the left
            l0 = self._limit(part[:, 0], part[:, 1], heading, top0, both=False)
            l0b = self._limit(part[:, 0], part[:, 1], heading, top0, both=True)
            l1 = self._limit(mirror, part[:, 1], heading, top1, both=True)
            length = torch.minimum(length, torch.where(two, torch.minimum(l0b, l1), l0))
        moves = length >= 0.02
        if not self.drags:
            valid0, valid1 = valid0 & ~top0, valid1 & ~top1
        valid0 = valid0 & moves
        valid1 = valid1 & moves & two
        if bool(two.any()):                                          # both or neither when two are asked for
            both_ok = valid0 & valid1
            valid0 = torch.where(two, both_ok, valid0)
            valid1 = torch.where(two, both_ok, valid1)
        # an unused second hand: no length, side height, not on top (slab_policy.sweeps_from_switch)
        length1 = torch.where(two, length, 0.0)
        h1 = torch.where(two, h1, torch.full_like(h1, sp.SIDE_HEIGHT))
        top1 = top1 & two
        right = x0 >= 0                                              # left hand first, as slab_policy does
        stack = lambda p, q: torch.stack([torch.where(right, q, p), torch.where(right, p, q)], 1)
        zeros = torch.zeros_like(length)
        return (stack(valid0, valid1), stack(x0, x1), stack(y0, y1), stack(h0, h1), stack(h0, h1),
                stack(heading, heading), stack(length, length1), stack(top0, top1), stack(asked, torch.where(two, asked, 0.0)),
                stack(zeros, zeros))

    # ---- RSL-RL VecEnv interface
    def get_observations(self):
        return self._observations()

    def step(self, actions):
        offset, yaw = self._pose()
        before = self._error(offset, yaw)
        corners_before = self._corners().clamp(min=0.0).mean(1) if (self.action_3d and self.with_corners) else None
        seen_before = (self.seen_offset.clone(), self.seen_yaw.clone())
        true_before = (offset.clone(), yaw.clone())
        hands_valid, x, y, height, height_end, heading, length, on_top, asked, grip = self._plan(actions, offset, yaw)
        self._sweep(hands_valid, x, y, height, heading, length, height_end=height_end, grip=(grip if self.action_grip else None))
        valid = hands_valid.any(1)                                   # the sweep did something
        self.episode_length_buf += 1
        # A world whose physics blew up (float32 Warp, about one sweep in 1500 here) ends without
        # reward or penalty, as if cut off by time, and starts afresh.
        broken = ~(torch.isfinite(self.sim.data.qpos).all(1) & torch.isfinite(self.sim.data.qvel).all(1))
        outcome = torch.where(broken, 0, self._outcome())
        offset, yaw = self._pose()
        reward = before - self._error(offset, yaw) - 0.02 - 0.1 * (~valid).float() + self.reward_of[outcome]
        if self.action_grip:
            # Tiny effort cost so grip stays open unless needed, plus finger-safety penalty on hard downward presses
            pressing_hard = (height_end < (self.rim + 0.02)).to(grip.dtype)
            reward = reward - 0.01 * grip.mean(1) - 0.04 * (grip * pressing_hard).mean(1)
        if corners_before is not None:
            corners_after = self._corners().clamp(min=0.0).mean(1)
            reward = reward + 0.35 * (corners_before - corners_after)
        if self.grip_turn_reward:
            yaw_before = true_before[1].abs()
            yaw_after = yaw.abs()
            moved = ((offset - true_before[0]).norm(dim=1) > 0.015) | ((yaw_before - yaw_after).abs() > math.radians(1.5))
            both_engaged = (hands_valid.all(1) & moved) if self.hands == 2 else (valid & moved)
            yaw_progress = (yaw_before - yaw_after) / 0.25
            yaw_aligned_bonus = ((yaw_before > math.radians(5.0)) & (yaw_after <= math.radians(3.0))).float() * 0.5
            reward = reward + 0.15 * both_engaged.float() + 0.6 * yaw_progress + yaw_aligned_bonus
        self._observe(torch.arange(self.num_envs, device=self.device))   # what the robot sees after this sweep
        if self.with_history:                                        # Derck's layout: what was done, what changed
            change = lambda now, then: torch.cat([(now[0] - then[0]) / sp.POSE_SCALE,
                                                  (wrap(now[1] - then[1]) / 0.5)[:, None]], 1).float()
            self.last_action = actions[:, :4].clamp(-1, 1).float()
            self.moved_true = change((offset, yaw), true_before)
            self.moved_seen = change((self.seen_offset, self.seen_yaw), seen_before)
        stopped = torch.zeros_like(broken)
        aligned = torch.zeros_like(broken)
        if self.stop_rule:                                           # the robot stops sweeping on what it sees
            stopped = self._ready() & (outcome == 0) & ~broken
            truly = self._lined_up(offset, yaw)
            aligned = stopped & truly                                # lined up on the rails: ready for the press
            reward = reward + torch.where(aligned, se.REWARD["near edge up"], torch.where(stopped, -1.0, 0.0))
        reward = torch.where(broken, 0.0, reward)
        terminated = (((outcome != 0) & ~self.goes_on[outcome]) | stopped) & ~broken
        truncated = (self.episode_length_buf >= self.horizon) | broken
        done = terminated | truncated
        extras = {"time_outs": truncated & ~terminated, "log": {"blown_up_worlds": broken.float().mean()}}
        finished = int((done & ~broken).sum())
        if finished:
            done_ok = done & ~broken
            strict = self.success_of[outcome[done_ok]]
            extras["log"]["success"] = (strict | aligned[done_ok]).float().mean()
            extras["log"]["success_in_cavity"] = strict.float().mean()
            if self.stop_rule:
                extras["log"]["end/aligned_on_rails"] = aligned[done_ok].float().mean()
                extras["log"]["end/stopped_wrongly"] = (stopped & ~aligned)[done_ok].float().mean()
            for index, name in enumerate(OUTCOMES):
                extras["log"]["end/" + name.replace(", ", "_").replace(" ", "_")] = (outcome[done_ok] == index).float().mean()
            extras["log"]["sweeps_per_episode"] = self.episode_length_buf[done_ok].float().mean()
            extras["log"]["invalid_sweeps"] = (~valid).float().mean()
            if self.arm_cut:
                extras["log"]["arm_cut_sweeps"] = (hands_valid & (length < asked - 0.011)).float().mean()
        self._last = {"outcome": outcome, "valid": valid, "on_top": on_top, "broken": broken, "stopped": stopped,
                      "aligned": aligned,
                      "sweep": (x, y, height, heading, length)}
        self._reset(torch.nonzero(done).flatten())
        return self._observations(), reward.float(), done.long(), extras

    def reset(self):
        self._reset(torch.arange(self.num_envs, device=self.device))
        return self._observations(), {}


def runner_cfg(args):
    """PPO settings, in the form RSL-RL's OnPolicyRunner takes (via mjlab's config classes)."""
    from dataclasses import asdict

    from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    cfg = RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(128, 128), activation="elu", obs_normalization=False,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.6, "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(128, 128), activation="elu", obs_normalization=False),
        # Simulating a sweep costs far more than learning from it, so learn hard from each batch:
        # with 4096 worlds x 5 sweeps, 10 epochs x 16 minibatches is about 8 updates per 1000
        # sweeps (Stable-Baselines3 on the CPU does about 40; 5 x 4 here was 1).
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=args.lr, gamma=0.95, lam=0.95, entropy_coef=0.003,
                                       num_learning_epochs=args.epochs, num_mini_batches=args.minibatches,
                                       desired_kl=0.01),
        obs_groups={"actor": ("actor",), "critic": ("critic",)}, num_steps_per_env=args.steps_per_env,
        max_iterations=args.iterations, save_interval=args.save_interval, experiment_name="slab_mjlab",
        logger="tensorboard", seed=args.seed)
    cfg = asdict(cfg)
    for key in ("actor", "critic"):                                 # as mjlab's runner: RSL-RL's MLPModel rejects
        for option in ("cnn_cfg", "distribution_cfg", "rnn_type"):   # unused optional settings
            if cfg[key].get(option) is None:
                cfg[key].pop(option, None)
        if "rnn_type" not in cfg[key]:
            cfg[key].pop("rnn_hidden_dim", None)
            cfg[key].pop("rnn_num_layers", None)
    return cfg


def check(args):
    """Same start, physics and actions in slab_env.py (CPU) and here (world 0): compare after each sweep."""
    batch = SlabBatch(num_envs=args.envs, device=args.device, seed=args.seed, noise=False, pool_size=args.envs,
                      solver=args.solver, hands=args.hands, slab=args.slab, bimanual=args.bimanual,
                      filled_tray=args.filled_tray)
    cpu, rng = batch.cpu, np.random.default_rng(args.seed)
    import mujoco
    worst = 0.0
    for trial in range(args.trials):
        world = torch.tensor([0], device=batch.device)
        batch._reset(torch.arange(batch.num_envs, device=batch.device))
        mujoco.mj_resetData(cpu.model, cpu.data)                    # copy world 0 into the CPU env
        cpu.data.qpos[:] = batch.sim.data.qpos[0].cpu().numpy()
        cpu.data.qvel[:] = batch.sim.data.qvel[0].cpu().numpy()
        cpu.data.ctrl[:] = batch.sim.data.ctrl[0].cpu().numpy()
        model = cpu.model
        model.geom_friction[:] = batch.sim.model.geom_friction[0].cpu().numpy()   # trays, hands, installed batt
        model.actuator_forcerange[:] = batch.sim.model.actuator_forcerange[0].cpu().numpy()
        model.body_mass[cpu.slab_bodies] = batch.sim.model.body_mass[0, batch.slab_bodies].cpu().numpy()
        model.body_inertia[cpu.slab_bodies] = batch.sim.model.body_inertia[0, batch.slab_bodies].cpu().numpy()
        model.jnt_stiffness[:] = batch.sim.model.jnt_stiffness[0].cpu().numpy()
        mujoco.mj_forward(cpu.model, cpu.data)
        cpu.steps = 0
        for sweep in range(3):
            action = rng.uniform(-1, 1, batch.num_actions)
            if batch.hands == 1:
                numpy_sweeps = [sp.sweep_from_action(action, *cpu.pose(), cpu.stance)]
            elif batch.bimanual:
                numpy_sweeps = sp.sweeps_from_switch(action, *cpu.pose())
            else:
                numpy_sweeps = sp.sweeps_from_action(action, *cpu.pose())
            _, _, _, _, info = cpu.step(action)
            batch.step(torch.as_tensor(np.tile(action, (batch.num_envs, 1)), device=batch.device))
            torch_sweeps = [[float(v[0, h]) for v in batch._last["sweep"]] for h in range(batch.hands)]
            gap = max(float(np.abs(np.array(n[:5], float) - np.array(g)).max()) for n, g in zip(numpy_sweeps, torch_sweeps))
            gpu_outcome = OUTCOMES[int(batch._last["outcome"][0])]
            pose_gap = 0.0
            if gpu_outcome == "on top" and info["outcome"] == "on top":
                pose_gap = float(np.abs(batch.sim.data.xpos[0, batch.slab].cpu().numpy() - cpu.data.xpos[cpu.slab]).max())
                worst = max(worst, pose_gap)
            print(f"trial {trial} sweep {sweep}: action map gap {gap:.1e}; "
                  f"outcome cpu '{info['outcome']}' gpu '{gpu_outcome}'; slab position gap {1000 * pose_gap:.1f} mm")
            if info["outcome"] != "on top" or gpu_outcome != "on top":
                break
    print(f"largest slab position gap while both on top: {1000 * worst:.1f} mm")


def speed(args):
    batch = SlabBatch(num_envs=args.envs, device=args.device, seed=args.seed, solver=args.solver)
    actions = torch.rand(args.envs, batch.num_actions, device=batch.device) * 2 - 1
    batch.step(actions)
    torch.cuda.synchronize() if batch.device.type == "cuda" else None
    started = time.time()
    for _ in range(args.rounds):
        batch.step(torch.rand(args.envs, batch.num_actions, device=batch.device) * 2 - 1)
    torch.cuda.synchronize() if batch.device.type == "cuda" else None
    rate = args.rounds * args.envs / (time.time() - started)
    print(f"{rate:,.0f} sweeps per second with {args.envs} worlds")


def train(args):
    """PPO training. On several GPUs, start it with torchrun (one process per GPU, e.g.
    `torchrun --standalone --nproc_per_node=4 slab_mjlab.py train ...`): each process simulates its
    own --envs worlds on its own GPU and RSL-RL averages the gradients, so a 4-GPU iteration
    collects four times the experience in about the same time."""
    from rsl_rl.runners import OnPolicyRunner
    rank, world = int(os.getenv("LOCAL_RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    seed = args.seed
    if world > 1:                                                     # RSL-RL wants cuda:<local rank>
        args.device = f"cuda:{rank}"
        torch.cuda.set_device(rank)
        seed = args.seed + 1000 * int(os.getenv("RANK", "0"))        # different starts and physics per GPU
    batch = SlabBatch(num_envs=args.envs, device=args.device, stance=args.stance, seed=seed, solver=args.solver,
                      arm_cut=not args.no_arm_cut, cases=args.cases,
                      drags=not args.no_drags, noise_model=args.noise_model, stop_rule=args.stop_rule,
                      ranges=args.ranges, stop_tolerance=args.stop_tolerance, hands=args.hands, slab=args.slab,
                      filled_tray=args.filled_tray, with_history=args.with_history, with_corners=args.with_corners,
                      action_3d=args.action_3d, action_grip=args.action_grip, bimanual=args.bimanual,
                      rewards=args.rewards, horizon=args.horizon, continue_on=tuple(args.continue_on),
                      grip_turn_reward=args.grip_turn_reward)
    # one folder for all processes (only rank 0 writes): RUN_STAMP from the launcher, else the time
    log_dir = Path(args.out) / (os.getenv("RUN_STAMP") or time.strftime("%Y%m%d-%H%M%S"))
    env = batch
    if args.amp_demos:
        from tools.reference_motion import AMPWrapper
        env = AMPWrapper(batch, args.amp_demos, style_weight=args.amp_weight,
                         hands=args.hands, bimanual=args.bimanual,
                         with_history=args.with_history, horizon=args.horizon)
    runner = OnPolicyRunner(env, runner_cfg(args), str(log_dir), device=args.device)
    if args.resume:
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
    print(f"policies in {log_dir}")


def evaluate(args):
    """One episode per world with a trained policy, or with random sweeps when no checkpoint is given."""
    batch = SlabBatch(num_envs=args.envs, device=args.device, stance=args.stance, seed=args.seed + 7, solver=args.solver,
                      arm_cut=not args.no_arm_cut, cases=args.cases,
                      drags=not args.no_drags, noise_model=args.noise_model, stop_rule=args.stop_rule,
                      ranges=args.ranges, stop_tolerance=args.stop_tolerance, hands=args.hands, slab=args.slab,
                      filled_tray=args.filled_tray, with_history=args.with_history, with_corners=args.with_corners,
                      action_3d=args.action_3d, action_grip=args.action_grip, bimanual=args.bimanual,
                      rewards=args.rewards, horizon=args.horizon, continue_on=tuple(args.continue_on),
                      grip_turn_reward=args.grip_turn_reward)
    if args.checkpoint:
        from rsl_rl.runners import OnPolicyRunner
        runner = OnPolicyRunner(batch, runner_cfg(args), None, device=args.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=args.device)
    else:
        policy = lambda obs: torch.rand(args.envs, batch.num_actions, device=batch.device) * 2 - 1
    obs = batch.get_observations()
    ended = torch.zeros(args.envs, dtype=torch.bool, device=batch.device)
    final = torch.zeros(args.envs, dtype=torch.long, device=batch.device)
    with torch.inference_mode():
        for _ in range(batch.horizon):
            obs, _, done, _ = batch.step(policy(obs))
            fresh = done.bool() & ~ended
            final[fresh] = batch._last["outcome"][fresh]
            ended |= done.bool()
    shares = {name: f"{float((final == i).float().mean()):.0%}" for i, name in enumerate(OUTCOMES)}
    print(f"{args.envs} episodes: success {float(batch.success_of[final].float().mean()):.1%}; {shares}")


class NumpyPolicy:
    """A policy exported by `export`, run with numpy alone, with the predict() that slab_policy.decide
    and slab_env.py call on a Stable-Baselines3 model. Returns the mean action (deterministic)."""

    def __init__(self, path):
        weights = np.load(path)
        self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(int(weights["layers"]))]

    def predict(self, observation, deterministic=True):
        h = np.asarray(observation, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(h))                  # ELU, as in runner_cfg()
        return h, None


def export(args):
    """Write the actor of an RSL-RL checkpoint as plain arrays (w0, b0, w1, ...) for NumpyPolicy."""
    import re
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = next(value for key, value in state.items() if "actor" in key and isinstance(value, dict))
    linear = sorted({int(m.group(1)) for k in actor for m in [re.match(r"mlp\.(\d+)\.weight$", k)] if m})
    arrays = {"layers": np.array(len(linear))}
    for i, index in enumerate(linear):
        arrays[f"w{i}"] = actor[f"mlp.{index}.weight"].numpy()
        arrays[f"b{i}"] = actor[f"mlp.{index}.bias"].numpy()
    spread = [value for key, value in actor.items() if key.endswith("std_param")]
    if spread:                                                        # std_type "scalar": the std itself
        arrays["std"] = spread[0].numpy()                             # slab_policy.ArrayPolicy samples with it
    out = Path(args.out_policy or Path(args.checkpoint).with_suffix(".npz"))
    np.savez(out, **arrays)
    # The numpy version must give the torch version's actions.
    from rsl_rl.runners import OnPolicyRunner  # noqa: F401  (only to fail early if the format is unexpected)
    width = int(actor[f"mlp.{linear[0]}.weight"].shape[1])             # the policy's number of inputs
    probe = np.random.default_rng(0).uniform(-1, 1, (64, width)).astype(np.float32)
    h = torch.as_tensor(probe)
    for i, index in enumerate(linear):
        h = torch.nn.functional.linear(h, actor[f"mlp.{index}.weight"], actor[f"mlp.{index}.bias"])
        h = torch.nn.functional.elu(h) if i < len(linear) - 1 else h
    gap = np.abs(NumpyPolicy(out).predict(probe)[0] - h.numpy()).max()
    print(f"{out}: {len(linear)} layers, numpy matches torch to {gap:.1e}")


def _cpu_episode(job):
    """One slab_env.py episode on the CPU with a NumpyPolicy; returns the final outcome."""
    path, seed, stance = job
    policy, env = NumpyPolicy(path), se.SlabEnv(stance)
    obs = env.reset(seed=seed)
    for _ in range(env.horizon):
        obs, _, terminated, truncated, info = env.step(policy.predict(obs)[0])
        if terminated or truncated:
            break
    return info["outcome"]


def cpu_evaluate(args):
    """The exported policy in the original slab_env.py (CPU MuJoCo): does it transfer from Warp?"""
    from collections import Counter
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        outcomes = Counter(pool.map(_cpu_episode, [(args.policy, 50_000 + i, args.stance) for i in range(args.episodes)]))
    success = sum(outcomes[name] for name in se.SUCCESS) / args.episodes
    print(f"slab_env.py (CPU), {args.episodes} episodes: success {success:.1%}; "
          + ", ".join(f"{name} {count / args.episodes:.0%}" for name, count in outcomes.most_common()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("check", "speed", "train", "evaluate", "export", "cpu-evaluate"))
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stance", choices=("front", "any"), default="front")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=4, help="check: starts compared")
    parser.add_argument("--rounds", type=int, default=3, help="speed: batches of sweeps timed")
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--steps-per-env", type=int, default=10, help="sweeps per world per PPO iteration")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=10, help="train: passes over each batch")
    parser.add_argument("--minibatches", type=int, default=16, help="train: minibatches per pass")
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--out", default="runs/slab_mjlab")
    parser.add_argument("--resume", help="train: checkpoint to continue from")
    parser.add_argument("--amp-demos", help="train: reference-motion JSON/JSONL for AMP style reward")
    parser.add_argument("--amp-weight", type=float, default=0.25, help="train: AMP style reward weight")
    parser.add_argument("--checkpoint", help="evaluate: the model_*.pt to test")
    parser.add_argument("--out-policy", help="export: where the .npz goes (default: next to the checkpoint)")
    parser.add_argument("--policy", help="cpu-evaluate: an exported .npz")
    parser.add_argument("--episodes", type=int, default=256, help="cpu-evaluate: episodes")
    parser.add_argument("--workers", type=int, default=8, help="cpu-evaluate: processes")
    parser.add_argument("--hands", type=int, choices=(1, 2), default=1, help="Hand blocks (two: 8-number actions)")
    parser.add_argument("--bimanual", action="store_true",
                        help="Derck's 5-number layout: one hand's sweep plus a switch for the mirrored other hand")
    parser.add_argument("--filled-tray", action="store_true", help="Scenario 2: far tray filled, starts across the seam")
    parser.add_argument("--with-history", action="store_true",
                        help="Derck's history inputs: last action (4), seen change (2) and turn (1)")
    parser.add_argument("--with-corners", action="store_true",
                        help="3D-aware inputs: 4 tray-corner heights above seated (z_near_L, z_near_R, z_far_L, z_far_R)")
    parser.add_argument("--action-3d", action="store_true",
                        help="True 3D output per hand: 6D (x, y, dx, dy, z_start, z_end) -> 12D for two hands")
    parser.add_argument("--action-grip", action="store_true",
                        help="Continuous [0, 1] hand closeness/grip per hand (+1D per hand -> 14D with --action-3d --hands 2)")
    parser.add_argument("--push-only", action="store_true", help="Same as --no-drags")
    parser.add_argument("--no-away", action="store_true", help="Start kinds diagonal,toward,along")
    parser.add_argument("--slab", default="bends",
                        help="bends: slab_model.py (default); legacy (or rigid), coupled-strips, biaxial, biaxial-firm: "
                             "Derck's models in sim/flexible_slab.py")
    parser.add_argument("--no-arm-cut", action="store_true", help="Do not cut sweeps to slab_policy.sweep_limit")
    parser.add_argument("--cases", type=lambda s: tuple(s.split(",")), default=None,
                        help="Start kinds, comma-separated (default all of diagonal,toward,away,along; seam with --filled-tray)")
    parser.add_argument("--no-drags", action="store_true", help="Push-only: sweeps that start on the top do nothing")
    parser.add_argument("--noise-model", choices=("fixed", "confidence"), default="fixed",
                        help="confidence: per-episode camera quality, bias, and a 6th actor input")
    parser.add_argument("--range", dest="ranges", action="append", default=[], metavar="KEY=LOW,HIGH",
                        help="Override a slab_env.RANGES entry, e.g. timber_friction=0.6,1.4 (repeatable)")
    parser.add_argument("--stop-tolerance", metavar="ALONG_CM,YAW_DEG,ACROSS_LOW_CM,ACROSS_HIGH_CM",
                        help="Stop rule and 'lined up' tolerances (default 2,3,-4,0.5 as ready_to_press)")
    parser.add_argument("--reward", dest="rewards", action="append", default=[], metavar="OUTCOME=VALUE",
                        help='Override slab_env.REWARD, e.g. "near edge up=1" (repeatable)')
    parser.add_argument("--horizon", type=int, default=10, help="Sweeps per episode")
    parser.add_argument("--continue-on", action="append", default=[], metavar="OUTCOME",
                        help='An outcome that does not end the episode and earns nothing, e.g. "near edge up" (repeatable)')
    parser.add_argument("--stop-rule", action="store_true",
                        help="End an episode when ready_to_press holds for the seen pose (rewarded by the truth)")
    parser.add_argument("--grip-turn-reward", action="store_true",
                        help="Explicitly reward two-hand physical grip engagement and yaw-couple turning alignment")
    parser.add_argument("--solver", default="", help='MujocoCfg overrides of slab_env\'s options, e.g. "cone=elliptic,impratio=10,iterations=20"')
    args = parser.parse_args()
    args.no_drags = args.no_drags or args.push_only
    if args.no_away:
        args.cases = ("diagonal", "toward", "along")
    def option(key, value):
        if key in ("cone", "solver", "jacobian", "integrator"):
            return value
        return int(value) if key.endswith("iterations") else float(value)
    args.solver = {k: option(k, v) for k, v in (item.split("=") for item in args.solver.split(",") if item)}
    args.ranges = {key: tuple(float(v) for v in span.split(",")) for key, span in (item.split("=") for item in args.ranges)}
    args.rewards = {key: float(value) for key, value in (item.rsplit("=", 1) for item in args.rewards)}
    if args.stop_tolerance:
        along, yaw, low, high = (float(v) for v in args.stop_tolerance.split(","))
        args.stop_tolerance = (along / 100, math.radians(yaw), low / 100, high / 100)
    {"check": check, "speed": speed, "train": train, "evaluate": evaluate, "export": export,
     "cpu-evaluate": cpu_evaluate}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

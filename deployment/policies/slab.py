"""Line the slab up over its cavity with sweeps chosen by the PPO policy from slab_env.py.

A policy with 4 outputs sweeps with one hand at a time; one with 8 outputs uses both hands at
once: each pushes, or holds the slab down while the other pushes, or stays up.

    arms out sideways and over the tray
    repeat:  read the slab pose  ->  policy picks a sweep  ->  plan it for the arms  ->  sweep
    until the pose is ready for pressing, the sweeps run out or nothing new arrives
    arms back the way they came, hand the arms back

Everything about the motion comes from the repo root: slab_policy.py (pose -> sweep), press.py
(arm poses for a sweep, collision-checked against robot and tray) and g1_arms.py (playback with
speed limit, gravity feedforward, force guards, and retreat along the path it came by).

The slab pose comes from a small JSON file that vision keeps rewriting:

    {"along_cm": 4.0, "across_cm": -6.0, "yaw_deg": 12.0, "t": 1764300000.0}

along: slab centre minus cavity centre along the tray, +x to the robot's RIGHT. across: the same
across the tray, positive away from the robot. yaw: anticlockwise seen from above. t: unix time
of the image. A pose is used only if it is newer than the end of the last sweep. To test without
vision, write the file by hand:  python slab_policy.py pose 4 -6 12

The file may also carry "confidence": how good this pose is, from 1 (about half a centimetre and
one degree) down to 0.1 (about 3 cm and 8 degrees). Only policies trained with the camera model
(six inputs) use it; without it the "confidence" setting below is taken.

Settings come from deployment/slab.json if it exists (all optional):

    {"policy": "runs/slab_ppo/best.zip",       policy file: .zip from slab_env.py or .npz from slab_mjlab.py;
                                               without one the arms only go to the waiting pose and back
     "sample": false,                          false: the policy's most likely sweep, the same for the same pose;
                                               true: draw each sweep from the policy's distribution
     "drags": true,                            false: push-only. A hand that would press on top of the slab and drag
                                               it stays up instead (one hand: another sweep is drawn)
     "stop": "ready",                          when to stop sweeping: "ready" = the pose is lined up for pressing;
                                               "seated" = the pose file says "seated": true (vision sees the slab
                                               flush with the rim), for policies that seat the slab themselves
     "confidence": 0.5,                        pose quality to assume when the pose file gives none
     "pose_file": "deployment/logs/slab_pose.json",
     "max_sweeps": 10, "pose_timeout": 60,     10 sweeps is what the policy was trained with
     "model_dir": "../ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq",
     "press": ["--standoff", "0.20", "--lean-deg", "12"],     options of press.py: where the tray is, how to move
     "hand_q": null}                           12 finger targets to hold, 0 closed .. 1 open, or null to leave the
                                               hands alone. The arm paths are planned for CLOSED fists.

Needs mujoco on top of the deployment env, and for a .zip policy also stable-baselines3 with torch:

    uv run --with mujoco --with stable-baselines3 --with torch run_policy.py --policy slab --sim

--sim is run_policy.py's stand-in robot: joints follow the commands with a lag, without physics
and without a tray. It shows that the sequence runs, not that a sweep moves a slab.

STOPPING. Ctrl-C once: the arms stop what they are doing, go back the way they came and are handed
back. Ctrl-C a second time, --duration running out, or an error in the loop: run_policy.py ramps
the blend weight down where the arms are, and from over the tray the built-in controller then
swings them home through the rail. The arms also go back the way they came when no new pose
arrives for pose_timeout seconds.
"""
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from g1.joints import ARM_SDK_JOINTS
from g1.types import Action, Obs

from .router import PRIMITIVE_SKILLS, build_router

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SKILL_FILES = {
    "align_front": "runs/5090_live/v4_g1_safe_tight_iter125.npz",
    "pull_back": "runs/5090_live/v3_single_tight_pull_iter125.npz",
    "seam_bridge": "runs/5090_live/v2_s2_seam_iter50.npz",
}
DEFAULTS = {
    "policy": None,
    "skills": None,
    "router": "heuristic",
    "primitives": False,
    "adjacent_tray_filled": False,
    "sample": False,
    "drags": True,
    "stop": "ready",
    "confidence": 0.5,
    "pose_file": "deployment/logs/slab_pose.json",
    "max_sweeps": 14,
    "pose_timeout": 60.0,
    "model_dir": None,
    "press": [],
    "hand_q": None,
    "finish_press": False,
    "finish_press_passes": 1,
    "max_length": None,
}


class StopRequested(Exception):
    """Raised in the Player thread when someone asked for the arms to go back."""


def to_ours(values):
    """Reorder 17 arm_sdk values from Action order (left arm, right arm, waist) to g1_arms order (waist first)."""
    values = np.asarray(values, float)
    return np.concatenate([values[14:17], values[0:14]])


def to_theirs(values):
    values = np.asarray(values, float)
    return np.concatenate([values[3:17], values[0:3]])


class LoopRobot:
    """What g1_arms.Player drives. Player runs its own loop in a thread; this hands each command
    to run_policy.py's loop and gives Player the next observation in return."""

    def __init__(self, dt):
        self.dt, self.label = dt, ""
        self._obs = None
        self._command = None
        self._new_obs, self._new_command = threading.Event(), threading.Event()
        self.stopped = False
        self.stop_requested, self.may_stop = threading.Event(), True

    def state(self):
        if self.stopped:
            raise RuntimeError("the control loop has stopped")
        return to_ours(self._obs.arm_q), to_ours(self._obs.dq[ARM_SDK_JOINTS])

    def command(self, q, dq, kp, kd, tau, weight):
        self._command = (np.array(q), np.array(kp), np.array(kd), np.array(tau), float(weight), self.label)

    def tick(self):
        if self.may_stop and self.stop_requested.is_set():
            self.may_stop = False                                 # once: the way back runs through tick() too
            raise StopRequested("asked to stop")
        self._new_obs.clear()
        self._new_command.set()
        if not self._new_obs.wait(timeout=2.0):
            self.stopped = True
            raise RuntimeError("the control loop stopped calling the policy")

    def exchange(self, obs, wait=0.008):
        """Called by the control loop: take this observation, return the newest command (the last
        one again while the Player thread is busy planning)."""
        self._obs = obs
        self._new_command.clear()
        self._new_obs.set()
        self._new_command.wait(wait)
        return self._command


class SlabSweepPolicy:
    name = "slab"

    def _load_skills_and_router(self, slab_policy):
        """Load configured (or default) skill policies and build the skill router."""
        loaded_by_path = {}

        def _load_cached(rel_or_abs_path):
            resolved = (REPO / rel_or_abs_path).resolve()
            if resolved not in loaded_by_path:
                loaded_by_path[resolved] = slab_policy.load_policy(str(resolved))
            return loaded_by_path[resolved]

        self.ppo = _load_cached(self.cfg["policy"]) if self.cfg.get("policy") else None
        self.skills = {}
        skills_cfg = self.cfg.get("skills")
        if isinstance(skills_cfg, dict):
            for skill_name, skill_path in skills_cfg.items():
                if skill_path:
                    self.skills[skill_name] = _load_cached(skill_path)
        else:
            for skill_name, rel_path in DEFAULT_SKILL_FILES.items():
                if (REPO / rel_path).is_file():
                    self.skills[skill_name] = _load_cached(rel_path)

        if not self.skills and self.ppo is not None:
            self.skills["align_front"] = self.ppo
        if self.ppo is None and self.skills:
            self.ppo = self.skills.get("align_front") or next(iter(self.skills.values()))

        avail_skills = list(self.skills.keys())
        if self.cfg.get("primitives"):
            avail_skills.extend(PRIMITIVE_SKILLS)
        self.router = build_router(self.cfg, avail_skills)

    def reset(self, obs: Obs):
        sys.path.insert(0, str(REPO))
        import g1_arms as g
        import press
        import slab_policy

        self.g, self.press, self.slab_policy = g, press, slab_policy
        self.cfg = dict(DEFAULTS)
        settings = REPO / "deployment/slab.json"
        if settings.is_file():
            self.cfg.update(json.loads(settings.read_text()))
        self.pose_file = REPO / self.cfg["pose_file"]
        self.press_cfg = press.parse(["sweep"] + [str(v) for v in self.cfg["press"]])
        directory = g.model_directory(self.cfg["model_dir"] and str((REPO / self.cfg["model_dir"]).resolve()))
        print("slab policy: planning the way over the tray (about 20 s)...", flush=True)
        self.wrist = g.Body(directory, self.press_cfg.face)
        self.hand = g.Body(directory, self.press_cfg.face, along=self.press_cfg.sweep_contact)
        self.checker = press.Checker(press.TrayScene(directory, self.press_cfg), self.press_cfg)
        self.layout = press.plan(self.wrist, self.checker, self.press_cfg)
        if self.layout is None:
            raise RuntimeError("no clear way to bring the arms over the tray: check standoff and lean in deployment/slab.json")
        self._load_skills_and_router(slab_policy)
        self.hand_q = None if self.cfg["hand_q"] is None else np.asarray(self.cfg["hand_q"], np.float32)
        self.notes, self.finished = [], False
        self.robot = LoopRobot(dt=0.02)
        self.robot._obs = obs
        self.previous_interrupt = None
        try:                                                      # from here on the first Ctrl-C means "go back"
            self.previous_interrupt = signal.signal(signal.SIGINT, self._interrupt)
        except ValueError:
            pass                                                  # not the main thread: Ctrl-C stays as it was
        self.thread = threading.Thread(target=self._sequence, daemon=True)
        self.thread.start()

    # ---- the control loop's side
    def stop(self):
        """Ask for the arms to go back the way they came and be handed back."""
        self.robot.stop_requested.set()

    def _interrupt(self, signum, frame):
        """Ctrl-C. The first one sends the arms back the way they came. One more, or one after the
        arms were handed back, does what Ctrl-C did before this policy started."""
        if self.finished or self.robot.stop_requested.is_set():
            signal.signal(signal.SIGINT, self.previous_interrupt or signal.default_int_handler)
            raise KeyboardInterrupt
        self.stop()
        os.write(2, b"\nslab policy: Ctrl-C: the arms go back the way they came. "
                    b"Ctrl-C again hands them back where they are, which is not safe over the tray.\n")

    def act(self, obs: Obs):
        command = self.robot.exchange(obs)
        if command is None or (self.finished and command[4] <= 0.0):
            return None                                           # nothing to send: the built-in controller has the arms
        q, kp, kd, tau, weight, label = command
        return Action(arm_q=to_theirs(q).astype(np.float32), arm_kp=to_theirs(kp), arm_kd=to_theirs(kd),
                      arm_tau_ff=to_theirs(tau), hand_q=self.hand_q, weight=weight,
                      info={"policy": self.name, "phase": label, "notes": self.notes[-3:]})

    # ---- the Player thread's side
    def _note(self, text):
        self.notes.append(text)
        print(f"slab policy: {text}", flush=True)

    def _pose(self, player, after):
        """Wait, holding still, for a slab pose newer than `after`. Returns (along, across, yaw,
        confidence) in metres and radians, or None when none arrives in time."""
        deadline = time.time() + self.cfg["pose_timeout"]
        while time.time() < deadline:
            try:
                pose = json.loads(self.pose_file.read_text())
                if pose["t"] > after:
                    return (pose["along_cm"] / 100, pose["across_cm"] / 100, np.radians(pose["yaw_deg"]),
                            float(pose.get("confidence", self.cfg["confidence"])), bool(pose.get("seated", False)))
            except (OSError, ValueError, KeyError):
                pass                                              # no file yet, or caught half-written
            player.hold(0.2, label="waiting for a slab pose")
        return None

    def _plan(self, pose, number, rng):
        """The policy's sweep for this slab pose, planned for the arms: (choice, plan).

        If no hand would move, a drag comes up while drags are off, or the arms cannot make the
        sweep, sweeps drawn from the policy's distribution are tried instead: up to 20 draws and
        3 failed plans. (None, None) when none of them works. For a two-hand policy the plan is
        a list of two (None for a hand that stays up) and choice["roles"] says what each does.
        """
        left = 1 - (number - 1) / self.cfg["max_sweeps"]
        sample, failed, shortest = bool(self.cfg["sample"]), 0, self.slab_policy.SHORTEST
        as_sweep = lambda c: (c["x"], c["y"], c["height_above_rim"], c["heading"], c["length"])
        for _ in range(20):
            choice = self.slab_policy.decide(self.ppo, *pose[:3], sweeps_left=left, sample=sample, confidence=pose[3],
                                             history=self._history(pose))
            sample = True                                         # every further try is drawn at random
            if "sweeps" in choice:                                # both hands: the rule of slab_env.SlabEnv.roles
                choice["roles"] = [("move" if self.cfg["drags"] or not c["on_top"] else None) if c["length"] >= shortest
                                   else ("hold" if c["on_top"] else None) for c in choice["sweeps"]]
                if "move" not in choice["roles"]:
                    continue
                try:
                    return choice, self.press.plan_sweeps(self.hand, self.checker, self.press_cfg, self.layout,
                                                          [as_sweep(c) for c in choice["sweeps"]], choice["roles"], rng)
                except self.g.Abort as problem:
                    failed += 1
                    self._note(f"sweep {number}: the arms cannot make the two-hand sweep ({problem}); trying another")
            elif choice["length"] >= shortest and (self.cfg["drags"] or not choice["on_top"]):
                sweep = as_sweep(choice)
                try:
                    return choice, self.press.plan_sweep(self.hand, self.checker, self.press_cfg, self.layout, sweep, rng)
                except self.g.Abort as problem:
                    failed += 1
                    self._note(f"sweep {number}: the arms cannot sweep from ({sweep[0]:+.2f}, {sweep[1]:+.2f}) m "
                               f"towards {np.degrees(sweep[3]):+.0f} deg ({problem}); trying another")
            if failed >= 3:
                break
        return None, None

    def _history(self, pose):
        """For policies that take it: their last action and how the slab pose changed since then."""
        if self.acted is None:
            return None
        before, action = self.acted
        return action, (pose[0] - before[0], pose[1] - before[1]), pose[2] - before[2]

    def _both(self, player, number, choice, planned):
        """Announce and play a two-hand sweep."""
        told = []
        for name, c, role, plan in zip(("left", "right"), choice["sweeps"], choice["roles"], planned):
            if role == "move":
                told.append(f"{name} {'drags on top' if c['on_top'] else 'pushes'} from ({c['x']:+.2f}, {c['y']:+.2f}) m, "
                            f"{100 * plan['covered']:.0f} cm towards {np.degrees(c['heading']):+.0f} deg")
            else:
                told.append(f"{name} holds the slab down at ({c['x']:+.2f}, {c['y']:+.2f}) m" if role == "hold" else f"{name} stays up")
        self._note(f"sweep {number}: " + "; ".join(told))
        result = self.press.run_sweeps(player, self.hand, self.press_cfg, planned)
        self._note(f"sweep {number}: covered " + ", ".join(f"{side} {hand['covered_cm']:.0f} cm" for side, hand in
                                                           result["hands"].items() if hand["role"] == "move")
                   + (f", stopped: {result['stopped']}" if result["stopped"] else ""))

    def _recover(self, player):
        """After a stopped sweep: back to the waiting pose over the tray, the way the arms came.

        A straight move there from wherever an arm stopped is checked against nothing, and it ends
        up in the player's trail, which release() would later follow back down into the slab. If
        the arms cannot retrace either, the Abort ends the run and the arms are handed back.
        """
        player.back_to(self.layout["transit"][-1], label="recover")

    def _sequence(self):
        g, press, slab_policy, cfg = self.g, self.press, self.slab_policy, self.press_cfg
        player = g.Player(self.robot, self.wrist, speed=cfg.speed)
        rng = np.random.default_rng(0)
        self.acted = None                                         # (slab pose, action) of the last sweep made
        home = self.robot.state()[0]
        try:
            player.engage()
            player.move(self.layout["transit"], label="transit")
            self._note("arms are over the tray")
            last = time.time()
            prev_pose, last_action = None, np.zeros(4, dtype=np.float32)
            consecutive_aborts = 0
            recent_sweeps = []
            has_policy = bool(self.ppo or self.skills)
            for number in range(1, self.cfg["max_sweeps"] + 1 if has_policy else 0):
                pose = self._pose(player, last)
                if pose is None:
                    self._note("no new slab pose arrived: going back")
                    break
                if prev_pose is not None and recent_sweeps:
                    recent_sweeps[-1]["delta_cm"] = round(
                        float(np.hypot(pose[0] - prev_pose[0], pose[1] - prev_pose[1]) * 100.0), 3
                    )
                    recent_sweeps[-1]["delta_yaw_deg"] = round(
                        float(np.degrees(slab_policy.wrap(pose[2] - prev_pose[2]))), 2
                    )

                pose3 = pose[:3]
                conf = float(pose[3]) if len(pose) > 3 else float(self.cfg.get("confidence", 0.5))
                vision_seated = bool(pose[4]) if len(pose) > 4 else False
                if self.cfg.get("stop") == "seated" and vision_seated:
                    self._note("vision reports the slab seated")
                    break

                is_ready = slab_policy.ready_to_press(pose3[:2], pose3[2])
                if self.router is not None:
                    state = {
                        "along_cm": float(pose3[0] * 100.0),
                        "across_cm": float(pose3[1] * 100.0),
                        "yaw_deg": float(np.degrees(slab_policy.wrap(pose3[2]))),
                        "ready_to_press": is_ready,
                        "sweeps_used": number - 1,
                        "max_sweeps": int(self.cfg["max_sweeps"]),
                        "consecutive_aborts": consecutive_aborts,
                        "adjacent_tray_filled": bool(self.cfg.get("adjacent_tray_filled", False)),
                        "recent_sweeps": recent_sweeps[-3:],
                    }
                    decision = self.router.route_async(
                        state, lambda dt: player.hold(dt, label="routing skill")
                    )
                    self._note(
                        f"route {number}: skill={decision.skill} source={decision.source} "
                        f"conf={decision.confidence:.2f} quality={decision.alignment_quality} "
                        f"sample={decision.use_stochastic_sample} ({decision.reason})"
                    )
                    if decision.skill == "abort":
                        self._note(f"router requested abort: {decision.reason}")
                        break
                    if decision.skill == "recover_hover":
                        self._note("router requested recover_hover")
                        self._recover(player)
                        last = time.time()
                        continue
                    if decision.skill == "finish_press":
                        self._note("the slab is lined up: ready for pressing")
                        if self.cfg.get("finish_press"):
                            press_layout = {**self.layout, "transit": [self.layout["transit"][-1]]}
                            for p_idx in range(int(self.cfg.get("finish_press_passes", 1))):
                                self._note(f"finishing press pass {p_idx + 1}")
                                press.run_pass(player, self.wrist, cfg, press_layout, pause=lambda _: None,
                                               limit=cfg.force, hold=cfg.hold)
                        break
                    if decision.skill in PRIMITIVE_SKILLS:
                        from sim.motion_primitives import execute_primitive
                        self._note(f"sweep {number} [primitive:{decision.skill}]: executing physical primitive")
                        try:
                            pres = execute_primitive(decision.skill, player, self.hand, self.checker, cfg, self.layout, pose3, rng=rng)
                            consecutive_aborts = 0
                            recent_sweeps.append({"sweep": number, "skill": decision.skill,
                                                  "covered_cm": float(pres.get("covered_cm", 0.0)),
                                                  "stopped": pres.get("stopped"), "aborted": False, "delta_cm": 0.0})
                        except g.Abort as problem:
                            consecutive_aborts += 1
                            recent_sweeps.append({"sweep": number, "skill": decision.skill, "covered_cm": 0.0,
                                                  "stopped": str(problem), "aborted": True, "delta_cm": 0.0})
                            self._note(f"sweep {number} primitive guard triggered ({problem}): recovering to hover")
                            self._recover(player)
                        prev_pose, last_action = pose3, np.zeros(4, dtype=np.float32)
                        last = time.time()
                        continue
                    active_skill = decision.skill
                    active_policy = self.skills.get(active_skill, self.ppo)
                    use_sample = bool(self.cfg["sample"]) or bool(decision.use_stochastic_sample)
                else:
                    if is_ready:
                        self._note("the slab is lined up: ready for pressing")
                        if self.cfg.get("finish_press"):
                            press_layout = {**self.layout, "transit": [self.layout["transit"][-1]]}
                            for p_idx in range(int(self.cfg.get("finish_press_passes", 1))):
                                self._note(f"finishing press pass {p_idx + 1}")
                                press.run_pass(player, self.wrist, cfg, press_layout, pause=lambda _: None,
                                               limit=cfg.force, hold=cfg.hold)
                        break
                    active_skill = "policy"
                    active_policy = self.ppo
                    use_sample = bool(self.cfg["sample"])

                if prev_pose is None:
                    history = (np.zeros(4, dtype=np.float32), np.zeros(2, dtype=np.float32), 0.0)
                else:
                    history = (last_action, np.array(pose3[:2]) - np.array(prev_pose[:2]), pose3[2] - prev_pose[2])
                choice = slab_policy.decide(active_policy, *pose3, sweeps_left=1 - (number - 1) / self.cfg["max_sweeps"],
                                            sample=use_sample, confidence=conf, history=history,
                                            max_length=self.cfg.get("max_length"))
                prev_pose = pose3
                last_action = np.asarray(choice["action"][:4], dtype=np.float32)
                self.acted = (pose, last_action)
                if "sweeps" in choice and not choice.get("bimanual"):
                    _, planned = self._plan(pose, number, rng)
                    if planned is None:
                        self._note(f"sweep {number}: found no two-hand sweep the arms can make: going back")
                        break
                    self._both(player, number, choice, planned)
                    last = time.time()
                    continue
                sweep = (choice["x"], choice["y"], choice["height_above_rim"], choice["heading"], choice["length"])
                kind = ("two-hand " if choice.get("bimanual") else "") + ("drag on top" if choice["on_top"] else "side push")
                self._note(f"sweep {number} [{active_skill}]: {kind} from ({sweep[0]:+.2f}, {sweep[1]:+.2f}) m, "
                           f"{100 * sweep[4]:.0f} cm towards {np.degrees(sweep[3]):+.0f} deg")
                try:
                    planner = press.plan_bimanual_sweep if choice.get("bimanual") else press.plan_sweep
                    planned = planner(self.hand, self.checker, cfg, self.layout, sweep, rng)
                except g.Abort as problem:
                    consecutive_aborts += 1
                    recent_sweeps.append({"sweep": number, "skill": active_skill, "covered_cm": 0.0,
                                          "stopped": str(problem), "aborted": True, "delta_cm": 0.0})
                    self._note(f"sweep {number} cannot be done by the arms ({problem}): going back")
                    break
                try:
                    result = press.run_sweep(player, self.hand, cfg, planned)
                    consecutive_aborts = 0
                    recent_sweeps.append({"sweep": number, "skill": active_skill,
                                          "covered_cm": float(result["covered_cm"]),
                                          "stopped": result["stopped"], "aborted": False, "delta_cm": 0.0})
                    self._note(f"sweep {number}: covered {result['covered_cm']:.0f} cm"
                               + (f", stopped: {result['stopped']}" if result["stopped"] else ""))
                except g.Abort as problem:
                    consecutive_aborts += 1
                    recent_sweeps.append({"sweep": number, "skill": active_skill, "covered_cm": 0.0,
                                          "stopped": str(problem), "aborted": True, "delta_cm": 0.0})
                    self._note(f"sweep {number} guard triggered ({problem}): recovering to hover")
                    self._recover(player)
                last = time.time()
            else:
                self._note("out of sweeps" if has_policy else "no policy file set: waiting pose only")
                player.hold(2.0)
        except Exception as problem:                               # an Abort, a stop request, or the loop went away
            self._note(f"stopped: {problem} (during: {self.robot.label or 'start'})")
        finally:
            self.robot.may_stop = False                           # nothing interrupts the way back
            try:
                player.release()
                away = np.degrees(np.abs(self.robot.state()[0] - home).max())
                self._note(f"arms handed back, {away:.0f} degrees from where they started")
            except Exception as problem:
                self._note(f"could not bring the arms back, holding them where they are: {problem}")
            finally:
                self.finished = True

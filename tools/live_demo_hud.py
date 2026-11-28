#!/usr/bin/env python3
"""Live terminal HUD for the Unitree G1 insulation-placement judges' monitor.

Zero-dependency (Python stdlib; uses ``rich`` if installed, with a clean ANSI
fallback). Reads ``deployment/logs/slab_pose.json`` (or ``--pose-file``) and an
optional router log (JSON/JSONL or ``run_policy.py`` stdout lines), or previews
a 3-Act simulated sequence via ``--demo-sim``.

Examples:
    .venv/bin/python tools/live_demo_hud.py --once --demo-sim
    .venv/bin/python tools/live_demo_hud.py --demo-sim --hz 1.0
    .venv/bin/python tools/live_demo_hud.py --pose-file deployment/logs/slab_pose.json
    .venv/bin/python tools/live_demo_hud.py --pose-file deployment/logs/slab_pose.json \\
        --router-log deployment/logs/slab_run.log
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Tight ready-to-press window (matches slab_policy.py READY_ALONG / READY_YAW / READY_ACROSS)
READY_ALONG_CM = 1.0
READY_YAW_DEG = 2.0
READY_ACROSS_MIN_CM = -2.5
READY_ACROSS_MAX_CM = 0.5

# Hard finish_press safety envelope (matches deployment/policies/router.py)
PRESS_SAFE_ALONG_CM = 3.0
PRESS_SAFE_YAW_DEG = 5.0
PRESS_SAFE_ACROSS_MIN_CM = -5.0
PRESS_SAFE_ACROSS_MAX_CM = 1.5

HAZARD_ABORT_THRESHOLD = 0.80

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POSE_FILE = REPO_ROOT / "deployment" / "logs" / "slab_pose.json"

# Matches lines printed by deployment/policies/slab.py:
#   slab policy: route 2: skill=couple_turn_ccw source=decisions conf=0.94 quality=poor sample=False (...)
ROUTE_LINE_RE = re.compile(
    r"route\s+(?P<step>\d+):\s+"
    r"skill=(?P<skill>\S+)\s+"
    r"source=(?P<source>\S+)\s+"
    r"conf=(?P<conf>[0-9.]+)\s+"
    r"quality=(?P<quality>\S+)\s+"
    r"sample=(?P<sample>True|False)\s*"
    r"(?:\((?P<reason>.*)\))?"
)
HAZARD_IN_REASON_RE = re.compile(r"hazard[=:]\s*([0-9.]+)")


@dataclass
class PoseState:
    along_cm: float = 0.0
    across_cm: float = 0.0
    yaw_deg: float = 0.0
    t: float = 0.0
    confidence: float | None = None
    seated: bool = False
    present: bool = False
    error: str | None = None


@dataclass
class RouterState:
    skill: str = "align_front"
    source: str = "heuristic"
    confidence: float = 1.0
    visual_hazard_prob: float = 0.0
    alignment_quality: str = "fair"
    use_stochastic_sample: bool = False
    reason: str = "waiting for pose"
    step: int = 0
    model: str = "gpt-6-luna"
    from_log: bool = False


@dataclass
class GuardStatus:
    booth_29_active: bool
    booth_29_detail: str
    booth_31_active: bool
    booth_31_detail: str
    press_safe: bool
    press_detail: str


# 3-Act dry-run preview frames for --demo-sim
DEMO_FRAMES: tuple[dict[str, Any], ...] = (
    {
        "act": "ACT 1 — Wedge-Trap Safe 20 N Seating (S02)",
        "pose": {"along_cm": 0.2, "across_cm": -3.0, "yaw_deg": 0.4, "confidence": 0.96, "seated": False},
        "router": {
            "step": 1,
            "skill": "square_push",
            "source": "decisions",
            "confidence": 0.95,
            "visual_hazard_prob": 0.03,
            "alignment_quality": "fair",
            "use_stochastic_sample": False,
            "reason": "gpt-6-luna: booth_29 guard active (-3.0 cm near) -> square_push before press",
        },
    },
    {
        "act": "ACT 1 — Wedge-Trap Safe 20 N Seating (S02 -> Ready)",
        "pose": {"along_cm": 0.3, "across_cm": -0.9, "yaw_deg": 0.6, "confidence": 0.97, "seated": False},
        "router": {
            "step": 2,
            "skill": "finish_press",
            "source": "decisions",
            "confidence": 0.98,
            "visual_hazard_prob": 0.02,
            "alignment_quality": "ready",
            "use_stochastic_sample": False,
            "reason": "gpt-6-luna: inside tight ready window -> 20 N back-of-wrist press (0.0 N fingers)",
        },
    },
    {
        "act": "ACT 2 — Crooked Batt + Live Decisions API + Human-Demo Skill (S11)",
        "pose": {"along_cm": -0.4, "across_cm": -1.5, "yaw_deg": -11.2, "confidence": 0.93, "seated": False},
        "router": {
            "step": 1,
            "skill": "couple_turn_ccw",
            "source": "decisions",
            "confidence": 0.94,
            "visual_hazard_prob": 0.06,
            "alignment_quality": "poor",
            "use_stochastic_sample": False,
            "reason": "gpt-6-luna: booth_31 guard active (-11.2 deg) -> bimanual couple_turn_ccw",
        },
    },
    {
        "act": "ACT 2 — Crooked Batt Fine Alignment (AMP RL Skill)",
        "pose": {"along_cm": -1.8, "across_cm": -1.2, "yaw_deg": -1.4, "confidence": 0.95, "seated": False},
        "router": {
            "step": 2,
            "skill": "align_front",
            "source": "decisions",
            "confidence": 0.91,
            "visual_hazard_prob": 0.04,
            "alignment_quality": "good",
            "use_stochastic_sample": False,
            "reason": "gpt-6-luna: yaw squared -> AMP RL align_front for final 1.0 cm along tolerance",
        },
    },
    {
        "act": "ACT 3 — Mid-Run Perturbation & Live Re-Routing",
        "pose": {"along_cm": 1.4, "across_cm": 3.4, "yaw_deg": 11.8, "confidence": 0.90, "seated": False},
        "router": {
            "step": 3,
            "skill": "couple_turn_cw",
            "source": "decisions",
            "confidence": 0.92,
            "visual_hazard_prob": 0.09,
            "alignment_quality": "poor",
            "use_stochastic_sample": False,
            "reason": "gpt-6-luna: mid-run perturbation detected (+11.8 deg, +3.4 cm) -> couple_turn_cw then pull_back",
        },
    },
    {
        "act": "ACT 3 — Recovered & Seated (20 N Complete)",
        "pose": {"along_cm": -0.2, "across_cm": -0.6, "yaw_deg": 0.5, "confidence": 0.98, "seated": True},
        "router": {
            "step": 5,
            "skill": "finish_press",
            "source": "decisions",
            "confidence": 0.99,
            "visual_hazard_prob": 0.01,
            "alignment_quality": "ready",
            "use_stochastic_sample": False,
            "reason": "gpt-6-luna: batt seated flush after perturbation recovery",
        },
    },
)


def wrap_deg(yaw_deg: float) -> float:
    """Wrap yaw angle into [-90, +90) degrees (180-deg symmetric slab)."""
    return ((yaw_deg + 90.0) % 180.0) - 90.0


def is_ready_to_press(along_cm: float, across_cm: float, yaw_deg: float) -> bool:
    yaw = wrap_deg(yaw_deg)
    return (
        abs(along_cm) <= READY_ALONG_CM
        and abs(yaw) <= READY_YAW_DEG
        and READY_ACROSS_MIN_CM <= across_cm <= READY_ACROSS_MAX_CM
    )


def evaluate_guards(pose: PoseState) -> GuardStatus:
    yaw = wrap_deg(pose.yaw_deg)
    booth_29 = (
        abs(pose.along_cm) <= 3.0
        and abs(yaw) <= 4.0
        and -4.5 <= pose.across_cm <= -1.0
    )
    booth_29_detail = (
        f"ACTIVE ({pose.across_cm:+.1f} cm near) -> square_push before press"
        if booth_29
        else "CLEAR (no near-rail bulge risk)"
    )

    booth_31 = abs(yaw) > 10.0
    turn_cmd = "couple_turn_cw" if yaw > 0 else "couple_turn_ccw"
    booth_31_detail = (
        f"ACTIVE ({yaw:+.1f} deg) -> {turn_cmd} before push/drop"
        if booth_31
        else f"CLEAR (|yaw|={abs(yaw):.1f} deg <= 10.0 deg)"
    )

    press_safe = (
        abs(pose.along_cm) <= PRESS_SAFE_ALONG_CM
        and abs(yaw) <= PRESS_SAFE_YAW_DEG
        and PRESS_SAFE_ACROSS_MIN_CM <= pose.across_cm <= PRESS_SAFE_ACROSS_MAX_CM
    )
    press_detail = (
        "ARMED (within safety envelope; 20 N back-of-wrist / 0.0 N fingers)"
        if press_safe
        else "LOCKED (outside finish_press geometric safety envelope)"
    )
    return GuardStatus(
        booth_29_active=booth_29,
        booth_29_detail=booth_29_detail,
        booth_31_active=booth_31,
        booth_31_detail=booth_31_detail,
        press_safe=press_safe,
        press_detail=press_detail,
    )


def infer_router_from_pose(pose: PoseState) -> RouterState:
    """Compute live deterministic preview when no router log is attached yet."""
    if not pose.present:
        return RouterState(
            skill="waiting",
            source="standby",
            confidence=0.0,
            visual_hazard_prob=0.0,
            alignment_quality="unknown",
            reason="waiting for slab_pose.json",
            from_log=False,
        )

    yaw = wrap_deg(pose.yaw_deg)
    ready = is_ready_to_press(pose.along_cm, pose.across_cm, yaw)
    err_cm = math.hypot(pose.along_cm, pose.across_cm)
    if ready:
        quality = "ready"
    elif err_cm <= 3.0 and abs(yaw) <= 5.0:
        quality = "good"
    elif err_cm <= 7.0 and abs(yaw) <= 10.0:
        quality = "fair"
    elif err_cm <= 14.0 and abs(yaw) <= 18.0:
        quality = "poor"
    else:
        quality = "very_poor"

    if pose.seated or ready:
        skill, reason = "finish_press", "pose inside tight ready window"
    elif pose.across_cm > 12.0:
        skill, reason = "seam_bridge", f"across={pose.across_cm:+.1f} cm > 12.0 cm"
    elif yaw > 10.0:
        skill, reason = "couple_turn_cw", f"booth_31 guard: yaw={yaw:+.1f} deg > +10 deg"
    elif yaw < -10.0:
        skill, reason = "couple_turn_ccw", f"booth_31 guard: yaw={yaw:+.1f} deg < -10 deg"
    elif abs(pose.along_cm) <= 3.0 and abs(yaw) <= 4.0 and -4.5 <= pose.across_cm <= -1.0:
        skill, reason = "square_push", f"booth_29 guard: near rail ({pose.across_cm:+.1f} cm)"
    elif pose.across_cm > 0.5:
        skill, reason = "pull_back", f"across={pose.across_cm:+.1f} cm > +0.5 cm"
    else:
        skill, reason = "align_front", "front-stance RL alignment"

    return RouterState(
        skill=skill,
        source="preview",
        confidence=1.0,
        visual_hazard_prob=0.0,
        alignment_quality=quality,
        use_stochastic_sample=False,
        reason=reason,
        from_log=False,
    )


def read_pose_file(path: Path) -> PoseState:
    if not path.is_file():
        return PoseState(present=False, error=f"not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return PoseState(
            along_cm=float(data["along_cm"]),
            across_cm=float(data["across_cm"]),
            yaw_deg=float(data["yaw_deg"]),
            t=float(data.get("t", path.stat().st_mtime)),
            confidence=None if data.get("confidence") is None else float(data["confidence"]),
            seated=bool(data.get("seated", False)),
            present=True,
        )
    except Exception as exc:
        return PoseState(present=False, error=f"read error: {exc}")


def read_router_log(path: Path | None) -> RouterState | None:
    """Parse latest router decision from a JSON, JSONL, or slab.py stdout log file."""
    if path is None or not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text:
        return None

    # 1. Try single JSON object
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "skill" in obj:
                return _router_from_dict(obj)
        except ValueError:
            pass

    # 2. Scan lines from bottom for JSONL or slab.py route lines
    for line in reversed(text.splitlines()):
        s = line.strip()
        if not s:
            continue
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and "skill" in obj:
                    return _router_from_dict(obj)
            except ValueError:
                pass
        match = ROUTE_LINE_RE.search(s)
        if match:
            reason = (match.group("reason") or "").strip()
            hz_match = HAZARD_IN_REASON_RE.search(reason)
            hazard = float(hz_match.group(1)) if hz_match else 0.0
            return RouterState(
                step=int(match.group("step")),
                skill=match.group("skill"),
                source=match.group("source"),
                confidence=float(match.group("conf")),
                visual_hazard_prob=hazard,
                alignment_quality=match.group("quality"),
                use_stochastic_sample=(match.group("sample") == "True"),
                reason=reason,
                from_log=True,
            )
    return None


def _router_from_dict(obj: dict[str, Any]) -> RouterState:
    return RouterState(
        step=int(obj.get("step", obj.get("sweep", 0))),
        skill=str(obj.get("skill", "unknown")),
        source=str(obj.get("source", "decisions")),
        confidence=float(obj.get("confidence", 0.0)),
        visual_hazard_prob=float(obj.get("visual_hazard_prob", obj.get("hazard", 0.0))),
        alignment_quality=str(obj.get("alignment_quality", "fair")),
        use_stochastic_sample=bool(obj.get("use_stochastic_sample", False)),
        reason=str(obj.get("reason", "")),
        model=str(obj.get("model", "gpt-6-luna")),
        from_log=True,
    )


def _bar(value: float, width: int = 18) -> str:
    clamped = max(0.0, min(1.0, float(value)))
    filled = int(round(clamped * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


class Ansi:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def _code(self, code: str) -> str:
        return f"\033[{code}m" if self.enabled else ""

    def wrap(self, text: str, *codes: str) -> str:
        if not self.enabled or not codes:
            return text
        return f"\033[{';'.join(codes)}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")

    def dim(self, text: str) -> str:
        return self.wrap(text, "2")

    def green(self, text: str) -> str:
        return self.wrap(text, "1", "32")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "1", "33")

    def red(self, text: str) -> str:
        return self.wrap(text, "1", "31")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "1", "36")

    def magenta(self, text: str) -> str:
        return self.wrap(text, "1", "35")


def render_ansi(
    pose: PoseState,
    router: RouterState,
    guards: GuardStatus,
    *,
    mode_label: str,
    act_banner: str | None = None,
    use_color: bool = True,
) -> str:
    c = Ansi(use_color)
    width = 82
    hr = "+" + ("-" * (width - 2)) + "+"
    now_str = time.strftime("%H:%M:%S")
    yaw = wrap_deg(pose.yaw_deg)

    along_ok = abs(pose.along_cm) <= READY_ALONG_CM
    across_ok = READY_ACROSS_MIN_CM <= pose.across_cm <= READY_ACROSS_MAX_CM
    yaw_ok = abs(yaw) <= READY_YAW_DEG
    ready = pose.present and along_ok and across_ok and yaw_ok

    if pose.seated:
        overall = c.green("SEATED FLUSH")
    elif ready:
        overall = c.green("READY TO PRESS (20 N)")
    elif not pose.present:
        overall = c.yellow("WAITING FOR POSE")
    elif guards.booth_31_active or guards.booth_29_active:
        overall = c.yellow("GUARD ACTIVE — RE-ROUTING")
    else:
        overall = c.cyan("ALIGNING")

    age_str = f"{max(0.0, time.time() - pose.t):4.1f}s ago" if pose.present and pose.t > 0 else "n/a"
    conf_pose = f"{pose.confidence:.2f}" if pose.confidence is not None else "n/a"

    def _status_tag(ok: bool, warn: bool = False) -> str:
        if ok:
            return c.green("PASS")
        return c.yellow("WARN") if warn else c.red("OUT ")

    def _fmt_metric(label: str, val_str: str, target_str: str, ok: bool, warn: bool = False) -> str:
        tag = _status_tag(ok, warn)
        val_colored = c.green(val_str) if ok else (c.yellow(val_str) if warn else c.red(val_str))
        return f"  {label:<10} {val_colored}   window: {target_str:<20} [{tag}]"

    # Router formatting
    src_badge = (
        c.magenta(f"LIVE {router.model} (POST /v1/decisions)")
        if router.source == "decisions"
        else c.yellow(f"LOCAL {router.source.upper()}")
    )
    hazard_str = f"{router.visual_hazard_prob:.2f} {_bar(router.visual_hazard_prob, 14)}"
    if router.visual_hazard_prob > HAZARD_ABORT_THRESHOLD:
        hazard_colored = c.red(hazard_str + " ABORT!")
    elif router.visual_hazard_prob >= 0.35:
        hazard_colored = c.yellow(hazard_str)
    else:
        hazard_colored = c.green(hazard_str)

    conf_str = f"{router.confidence:.2f} {_bar(router.confidence, 14)}"
    conf_colored = c.green(conf_str) if router.confidence >= 0.7 else c.yellow(conf_str)

    # Guard badges
    b29_badge = c.yellow("[! booth_29 NEAR-RAIL BULGE ]") if guards.booth_29_active else c.green("[OK booth_29 NEAR-RAIL BULGE]")
    b31_badge = c.red("[! booth_31 CROOKED-DROP JAM]") if guards.booth_31_active else c.green("[OK booth_31 CROOKED-DROP JAM]")
    prs_badge = c.green("[OK 20 N WRIST PRESS GUARD  ]") if guards.press_safe else c.dim("[-- 20 N WRIST PRESS GUARD  ]")

    lines: list[str] = [
        hr,
        f"  {c.bold('UNITREE G1 INSULATION PLACEMENT — LIVE DEMO HUD')}   [{c.cyan(mode_label)}]  {now_str}",
    ]
    if act_banner:
        lines.append(f"  {c.magenta(act_banner)}")
    lines += [
        hr,
        f"  STATUS: {overall}    pose age: {age_str}    vision conf: {conf_pose}",
        hr,
        f"  {c.bold('1. LIVE SLAB POSE')}  (tight ready window: ±1.0 cm / [-2.5, +0.5] cm / ±2.0 deg)",
    ]
    if pose.present:
        lines.append(
            _fmt_metric(
                "along_cm",
                f"{pose.along_cm:+6.2f} cm",
                "[-1.0, +1.0] cm",
                along_ok,
                warn=(abs(pose.along_cm) <= PRESS_SAFE_ALONG_CM),
            )
        )
        lines.append(
            _fmt_metric(
                "across_cm",
                f"{pose.across_cm:+6.2f} cm",
                "[-2.5, +0.5] cm",
                across_ok,
                warn=(PRESS_SAFE_ACROSS_MIN_CM <= pose.across_cm <= PRESS_SAFE_ACROSS_MAX_CM),
            )
        )
        lines.append(
            _fmt_metric(
                "yaw_deg",
                f"{yaw:+6.2f} deg",
                "[-2.0, +2.0] deg",
                yaw_ok,
                warn=(abs(yaw) <= PRESS_SAFE_YAW_DEG),
            )
        )
    else:
        lines.append(f"  {c.yellow('No pose file yet:')} {pose.error or 'waiting'}")

    lines += [
        hr,
        f"  {c.bold('2. SKILL ROUTER')}  ({src_badge})",
        f"  active skill : {c.cyan(router.skill):<28}  step: {router.step:<3}  quality: {c.bold(router.alignment_quality)}",
        f"  confidence   : {conf_colored}   stochastic_sample: {router.use_stochastic_sample}",
        f"  hazard score : {hazard_colored}   (abort > {HAZARD_ABORT_THRESHOLD:.2f})",
        f"  reason       : {router.reason[:64]}",
        hr,
        f"  {c.bold('3. FAILURE-MODE GUARD BADGES')}",
        f"  {b29_badge}  {guards.booth_29_detail}",
        f"  {b31_badge}  {guards.booth_31_detail}",
        f"  {prs_badge}  {guards.press_detail}",
        hr,
        f"  {c.dim('Robot E-Stop: Ctrl-C x1 = safe transit retreat | Ctrl-C x2 = immediate release | HUD: Ctrl-C exits')}",
        hr,
    ]
    return "\n".join(lines)


def try_render_rich(
    pose: PoseState,
    router: RouterState,
    guards: GuardStatus,
    *,
    mode_label: str,
    act_banner: str | None = None,
) -> bool:
    """Render using ``rich`` if available; return False to fall back to ANSI."""
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
    except ImportError:
        return False

    console = Console()
    yaw = wrap_deg(pose.yaw_deg)
    along_ok = abs(pose.along_cm) <= READY_ALONG_CM
    across_ok = READY_ACROSS_MIN_CM <= pose.across_cm <= READY_ACROSS_MAX_CM
    yaw_ok = abs(yaw) <= READY_YAW_DEG

    pose_tbl = Table.grid(padding=(0, 2))
    pose_tbl.add_column("Metric", style="bold")
    pose_tbl.add_column("Value")
    pose_tbl.add_column("Ready Window", style="dim")
    pose_tbl.add_column("Status")
    if pose.present:
        pose_tbl.add_row(
            "along_cm",
            f"[{'green' if along_ok else 'red'}]{pose.along_cm:+.2f} cm[/]",
            "[-1.0, +1.0] cm",
            "[bold green]PASS[/]" if along_ok else "[bold red]OUT[/]",
        )
        pose_tbl.add_row(
            "across_cm",
            f"[{'green' if across_ok else 'red'}]{pose.across_cm:+.2f} cm[/]",
            "[-2.5, +0.5] cm",
            "[bold green]PASS[/]" if across_ok else "[bold red]OUT[/]",
        )
        pose_tbl.add_row(
            "yaw_deg",
            f"[{'green' if yaw_ok else 'red'}]{yaw:+.2f} deg[/]",
            "[-2.0, +2.0] deg",
            "[bold green]PASS[/]" if yaw_ok else "[bold red]OUT[/]",
        )
    else:
        pose_tbl.add_row("status", f"[yellow]{pose.error or 'waiting'}[/]", "", "")

    router_tbl = Table.grid(padding=(0, 2))
    router_tbl.add_column("Field", style="bold")
    router_tbl.add_column("Value")
    router_tbl.add_row("Active Skill", f"[bold cyan]{router.skill}[/] (source={router.source}, quality={router.alignment_quality})")
    router_tbl.add_row("Confidence", f"{router.confidence:.2f} {_bar(router.confidence, 14)}")
    hz_style = "bold red" if router.visual_hazard_prob > HAZARD_ABORT_THRESHOLD else "green"
    router_tbl.add_row("Hazard Score", f"[{hz_style}]{router.visual_hazard_prob:.2f} {_bar(router.visual_hazard_prob, 14)}[/]")
    router_tbl.add_row("Reason", router.reason)

    guards_text = Text()
    guards_text.append(
        f"booth_29 Near-Rail Bulge : {guards.booth_29_detail}\n",
        style="bold yellow" if guards.booth_29_active else "green",
    )
    guards_text.append(
        f"booth_31 Crooked-Drop Jam: {guards.booth_31_detail}\n",
        style="bold red" if guards.booth_31_active else "green",
    )
    guards_text.append(
        f"20 N Wrist Press Guard   : {guards.press_detail}",
        style="green" if guards.press_safe else "dim",
    )

    title = f"UNITREE G1 LIVE DEMO HUD [{mode_label}] — {time.strftime('%H:%M:%S')}"
    if act_banner:
        console.print(Panel(act_banner, title=title, border_style="magenta"))
    else:
        console.rule(title)
    console.print(Panel(pose_tbl, title="1. Live Slab Pose", border_style="cyan"))
    console.print(Panel(router_tbl, title=f"2. {router.model} Decisions API Router", border_style="blue"))
    console.print(Panel(guards_text, title="3. Failure-Mode Guard Badges", border_style="yellow"))
    return True


def build_demo_frame(index: int) -> tuple[PoseState, RouterState, str]:
    frame = DEMO_FRAMES[index % len(DEMO_FRAMES)]
    p = frame["pose"]
    r = frame["router"]
    pose = PoseState(
        along_cm=float(p["along_cm"]),
        across_cm=float(p["across_cm"]),
        yaw_deg=float(p["yaw_deg"]),
        t=time.time(),
        confidence=float(p["confidence"]),
        seated=bool(p["seated"]),
        present=True,
    )
    router = RouterState(
        step=int(r["step"]),
        skill=str(r["skill"]),
        source=str(r["source"]),
        confidence=float(r["confidence"]),
        visual_hazard_prob=float(r["visual_hazard_prob"]),
        alignment_quality=str(r["alignment_quality"]),
        use_stochastic_sample=bool(r["use_stochastic_sample"]),
        reason=str(r["reason"]),
        model="gpt-6-luna",
        from_log=True,
    )
    return pose, router, str(frame["act"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Live terminal HUD for the Unitree G1 insulation-placement judges' monitor."
    )
    ap.add_argument(
        "--pose-file",
        type=Path,
        default=DEFAULT_POSE_FILE,
        help=f"Slab pose JSON file (default: {DEFAULT_POSE_FILE})",
    )
    ap.add_argument(
        "--router-log",
        type=Path,
        default=None,
        help="Optional JSON/JSONL or run_policy.py stdout log containing router decisions",
    )
    ap.add_argument(
        "--demo-sim",
        action="store_true",
        help="Dry-run preview cycling through the 3-Act live demo states",
    )
    ap.add_argument(
        "--once",
        action="store_true",
        help="Render a single frame and exit 0",
    )
    ap.add_argument(
        "--hz",
        type=float,
        default=2.0,
        help="Refresh rate in Hz for live/demo loop (default: 2.0)",
    )
    ap.add_argument(
        "--plain",
        action="store_true",
        help="Force stdlib ANSI renderer even if rich is installed",
    )
    ap.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color escape sequences",
    )
    args = ap.parse_args(argv)

    use_color = (not args.no_color) and (os.environ.get("NO_COLOR") is None)
    period = 1.0 / max(0.1, float(args.hz))
    frame_idx = 0

    try:
        while True:
            if args.demo_sim:
                pose, router, act_banner = build_demo_frame(frame_idx)
                mode_label = "DEMO-SIM"
                frame_idx += 1
            else:
                pose = read_pose_file(args.pose_file)
                router = read_router_log(args.router_log) or infer_router_from_pose(pose)
                act_banner = None
                mode_label = "LIVE"

            guards = evaluate_guards(pose)

            if not args.once and sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
                sys.stdout.flush()

            rendered_rich = False
            if not args.plain and not args.no_color:
                rendered_rich = try_render_rich(
                    pose, router, guards, mode_label=mode_label, act_banner=act_banner
                )
            if not rendered_rich:
                print(
                    render_ansi(
                        pose,
                        router,
                        guards,
                        mode_label=mode_label,
                        act_banner=act_banner,
                        use_color=use_color,
                    ),
                    flush=True,
                )

            if args.once:
                return 0
            time.sleep(period)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

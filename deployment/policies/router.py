"""Skill router for the Unitree G1 insulation-placement stack.

Supports three modes via ``build_router(cfg, available_skills)``:
- ``"decisions"``: OpenAI Decisions API (``POST /v1/decisions``, model ``gpt-6-luna``) with
  deterministic safety overrides and automatic fallback to ``HeuristicRouter``.
- ``"heuristic"``: deterministic rule-based router.
- ``"none"``: returns ``None`` (single-policy legacy mode).
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_BASE_URL = "https://api.openai.com/v1/decisions"
DEFAULT_TIMEOUT_S = 1.0
DEFAULT_SKILLS = ("align_front", "pull_back", "seam_bridge")
PRIMITIVE_SKILLS = ("couple_turn_cw", "couple_turn_ccw", "square_push", "bimanual_pull_back", "forearm_roll_press", "scoop_lift_slide", "top_taps")
ALIGNMENT_SCALE = ("very_poor", "poor", "fair", "good", "ready")
TERMINAL_AND_RECOVERY_SKILLS = ("finish_press", "recover_hover", "abort")


@dataclass(frozen=True)
class RouteDecision:
    skill: str
    use_stochastic_sample: bool
    visual_hazard_prob: float
    alignment_quality: str
    confidence: float
    source: str
    reason: str


def _sweep_movement_cm(entry: Mapping[str, Any]) -> float:
    """Extract slab movement in cm from a recorded sweep outcome."""
    if "delta_cm" in entry and entry["delta_cm"] is not None:
        return float(entry["delta_cm"])
    if "moved_cm" in entry and entry["moved_cm"] is not None:
        return float(entry["moved_cm"])
    if "delta_along_cm" in entry or "delta_across_cm" in entry:
        return math.hypot(
            float(entry.get("delta_along_cm", 0.0)),
            float(entry.get("delta_across_cm", 0.0)),
        )
    return float(entry.get("covered_cm", 0.0))


def _is_stalled(recent_sweeps: Sequence[Mapping[str, Any]]) -> bool:
    """True when the last 2 sweeps moved less than 0.5 cm total."""
    if len(recent_sweeps) < 2:
        return False
    total_cm = sum(_sweep_movement_cm(s) for s in recent_sweeps[-2:])
    return total_cm < 0.5


def _estimate_alignment_quality(
    along_cm: float,
    across_cm: float,
    yaw_deg: float,
    ready_to_press: bool,
) -> str:
    if ready_to_press:
        return "ready"
    err_cm = math.hypot(along_cm, across_cm)
    abs_yaw = abs(yaw_deg)
    if err_cm <= 3.0 and abs_yaw <= 5.0:
        return "good"
    if err_cm <= 7.0 and abs_yaw <= 10.0:
        return "fair"
    if err_cm <= 14.0 and abs_yaw <= 18.0:
        return "poor"
    return "very_poor"


def _within_finish_press_safety_window(along_cm: float, across_cm: float, yaw_deg: float) -> bool:
    """Hard geometric safety envelope required before allowing finish_press."""
    return abs(along_cm) <= 3.0 and abs(yaw_deg) <= 5.0 and -5.0 <= across_cm <= 1.5


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _encode_fresh_jpeg(image_file: str | Path | None, max_age_s: float = 5.0, max_dim: int = 512) -> str | None:
    """Load and downscale a fresh image file to a base64 JPEG data URL, or return None."""
    if not image_file:
        return None
    path = Path(image_file)
    try:
        stat = path.stat()
    except OSError:
        return None
    if max_age_s is not None and (time.time() - stat.st_mtime) > max_age_s:
        return None

    try:
        from PIL import Image

        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            raw = buf.getvalue()
    except Exception:
        # Fall back to raw bytes only if it is already a small JPEG.
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        if len(raw) > 512 * 1024:
            return None

    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


class HeuristicRouter:
    """Deterministic rule-based skill router."""

    def __init__(self, available_skills: Sequence[str] | None = None):
        skills = DEFAULT_SKILLS if available_skills is None else tuple(available_skills)
        self.available_skills: tuple[str, ...] = tuple(_dedupe_preserve_order(skills))

    def route(self, state: Mapping[str, Any]) -> RouteDecision:
        along_cm = float(state.get("along_cm", 0.0))
        across_cm = float(state.get("across_cm", 0.0))
        yaw_deg = float(state.get("yaw_deg", 0.0))
        ready_to_press = bool(state.get("ready_to_press", False))
        consecutive_aborts = int(state.get("consecutive_aborts", 0))
        adjacent_tray_filled = bool(state.get("adjacent_tray_filled", False))
        recent_sweeps = state.get("recent_sweeps") or ()

        use_sample = _is_stalled(recent_sweeps)
        quality = _estimate_alignment_quality(along_cm, across_cm, yaw_deg, ready_to_press)
        # Never retry a skill/primitive that just hit a planner/guard abort on the previous sweep.
        recently_aborted = {
            str(s.get("skill", ""))
            for s in recent_sweeps[-2:]
            if s.get("aborted") or (s.get("stopped") and "cannot" in str(s.get("stopped", "")).lower())
        }
        def _ok(skill_name: str) -> bool:
            return skill_name in self.available_skills and skill_name not in recently_aborted

        if consecutive_aborts >= 3:
            return RouteDecision(
                skill="abort",
                use_stochastic_sample=use_sample,
                visual_hazard_prob=0.0,
                alignment_quality=quality,
                confidence=1.0,
                source="heuristic",
                reason=f"consecutive_aborts={consecutive_aborts} >= 3",
            )

        if ready_to_press:
            square_count = sum(1 for s in recent_sweeps if s.get("skill") == "square_push")
            if across_cm < -2.2 and _ok("square_push") and square_count < 1:
                return RouteDecision(
                    skill="square_push",
                    use_stochastic_sample=False,
                    visual_hazard_prob=0.0,
                    alignment_quality="good",
                    confidence=1.0,
                    source="heuristic",
                    reason=f"wedge-trap guard: across_cm={across_cm:.1f} < -2.2 -> square_push before finish_press",
                )
            return RouteDecision(
                skill="finish_press",
                use_stochastic_sample=False,
                visual_hazard_prob=0.0,
                alignment_quality="ready",
                confidence=1.0,
                source="heuristic",
                reason="pose is ready_to_press",
            )

        if across_cm > 3.5 and _ok("bimanual_pull_back"):
            return RouteDecision(
                skill="bimanual_pull_back",
                use_stochastic_sample=False,
                visual_hazard_prob=0.0,
                alignment_quality=quality,
                confidence=1.0,
                source="heuristic",
                reason=f"across_cm={across_cm:+.1f} > 3.5 -> two-hand bimanual_pull_back",
            )

        if (adjacent_tray_filled or across_cm > 12.0) and _ok("seam_bridge"):
            why = "adjacent_tray_filled" if adjacent_tray_filled else f"across_cm={across_cm:.1f} > 12.0"
            return RouteDecision(
                skill="seam_bridge",
                use_stochastic_sample=use_sample,
                visual_hazard_prob=0.0,
                alignment_quality=quality,
                confidence=1.0,
                source="heuristic",
                reason=why,
            )

        if yaw_deg > 5.5 and _ok("couple_turn_cw"):
            return RouteDecision(
                skill="couple_turn_cw",
                use_stochastic_sample=False,
                visual_hazard_prob=0.0,
                alignment_quality=quality,
                confidence=1.0,
                source="heuristic",
                reason=f"+yaw={yaw_deg:+.1f} deg > 5.5 -> bimanual CW yaw couple",
            )

        if yaw_deg < -5.5 and _ok("couple_turn_ccw"):
            return RouteDecision(
                skill="couple_turn_ccw",
                use_stochastic_sample=False,
                visual_hazard_prob=0.0,
                alignment_quality=quality,
                confidence=1.0,
                source="heuristic",
                reason=f"-yaw={yaw_deg:+.1f} deg < -5.5 -> bimanual CCW yaw couple",
            )

        if use_sample and _ok("scoop_lift_slide"):
            return RouteDecision(
                skill="scoop_lift_slide",
                use_stochastic_sample=False,
                visual_hazard_prob=0.0,
                alignment_quality=quality,
                confidence=1.0,
                source="heuristic",
                reason="stalled on timber friction -> under-edge scoop lift-and-slide",
            )

        if (
            abs(along_cm) <= 3.0
            and abs(yaw_deg) <= 4.0
            and -4.5 <= across_cm <= -0.8
            and _ok("square_push")
        ):
            return RouteDecision(
                skill="square_push",
                use_stochastic_sample=False,
                visual_hazard_prob=0.0,
                alignment_quality=quality,
                confidence=1.0,
                source="heuristic",
                reason=(
                    f"lined up (along={along_cm:+.1f}cm, yaw={yaw_deg:+.1f}deg) but near "
                    f"(across={across_cm:+.1f}cm) -> two-hand square_push against far wall"
                ),
            )

        if across_cm > 0.5 and "pull_back" in self.available_skills:
            return RouteDecision(
                skill="pull_back",
                use_stochastic_sample=use_sample,
                visual_hazard_prob=0.0,
                alignment_quality=quality,
                confidence=1.0,
                source="heuristic",
                reason=f"across_cm={across_cm:.1f} > 0.5",
            )

        default_skill = (
            "align_front"
            if ("align_front" in self.available_skills or not self.available_skills)
            else self.available_skills[0]
        )
        return RouteDecision(
            skill=default_skill,
            use_stochastic_sample=use_sample,
            visual_hazard_prob=0.0,
            alignment_quality=quality,
            confidence=1.0,
            source="heuristic",
            reason=f"default front alignment (along={along_cm:+.1f} cm, across={across_cm:+.1f} cm, yaw={yaw_deg:+.1f} deg)",
        )

    def route_async(
        self,
        state: Mapping[str, Any],
        hold_fn: Callable[[float], Any] | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> RouteDecision:
        return self.route(state)


class OpenAIDecisionsRouter:
    """Skill router backed by the OpenAI Decisions API (POST /v1/decisions) with hard safety overrides."""

    def __init__(
        self,
        available_skills: Sequence[str] | None = None,
        *,
        model: str = DEFAULT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        image_file: str | Path | None = None,
        image_max_age_s: float = 5.0,
        min_confidence: float = 0.5,
        fallback: HeuristicRouter | None = None,
    ):
        skills = DEFAULT_SKILLS if available_skills is None else tuple(available_skills)
        self.available_skills: tuple[str, ...] = tuple(_dedupe_preserve_order(skills))
        self.model = model
        self.timeout_s = float(timeout_s)
        self._explicit_api_key = api_key
        self.base_url = base_url
        self.image_file = image_file
        self.image_max_age_s = float(image_max_age_s)
        self.min_confidence = float(min_confidence)
        self.fallback = fallback if fallback is not None else HeuristicRouter(self.available_skills)

    def _resolve_api_key(self) -> str | None:
        key = self._explicit_api_key if self._explicit_api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not (key and key.strip()):
            key_file = Path.home() / ".config/openai/api_key"
            if key_file.is_file():
                try:
                    key = key_file.read_text(encoding="utf-8")
                except OSError:
                    key = None
        return key.strip() if key and key.strip() else None

    def _fallback_decision(self, state: Mapping[str, Any], prefix: str) -> RouteDecision:
        fb = self.fallback.route(state)
        return RouteDecision(
            skill=fb.skill,
            use_stochastic_sample=fb.use_stochastic_sample,
            visual_hazard_prob=fb.visual_hazard_prob,
            alignment_quality=fb.alignment_quality,
            confidence=fb.confidence,
            source="heuristic",
            reason=f"{prefix}; fallback: {fb.reason}",
        )

    def _build_payload(self, state: Mapping[str, Any]) -> dict[str, Any]:
        choices = _dedupe_preserve_order(list(self.available_skills) + list(TERMINAL_AND_RECOVERY_SKILLS))
        recent = list(state.get("recent_sweeps") or [])[-3:]
        evidence: dict[str, Any] = {
            "pose": {
                "along_cm": round(float(state.get("along_cm", 0.0)), 3),
                "across_cm": round(float(state.get("across_cm", 0.0)), 3),
                "yaw_deg": round(float(state.get("yaw_deg", 0.0)), 3),
                "ready_to_press": bool(state.get("ready_to_press", False)),
            },
            "progress": {
                "sweeps_used": int(state.get("sweeps_used", 0)),
                "max_sweeps": int(state.get("max_sweeps", 14)),
                "consecutive_aborts": int(state.get("consecutive_aborts", 0)),
                "adjacent_tray_filled": bool(state.get("adjacent_tray_filled", False)),
            },
            "recent_sweeps": recent,
            "available_skills": list(self.available_skills),
        }

        image_path = state.get("image_file") or self.image_file
        image_data_url = _encode_fresh_jpeg(image_path, max_age_s=self.image_max_age_s)
        input_items: list[dict[str, Any]] = [
            {"type": "input_text", "text": json.dumps(evidence, separators=(",", ":"))}
        ]
        if image_data_url is not None:
            input_items.append({"type": "input_image", "image_url": image_data_url})

        choice_descriptions = {
            "align_front": "General front-stance alignment RL policy (use when across_cm <= 0.5 and |yaw_deg| <= 10 and adjacent tray is not filled).",
            "pull_back": "Pull-back / longitudinal specialist RL policy (use when across_cm > 0.5 and <= 12.0).",
            "seam_bridge": "Bimanual across-seam RL policy (use when adjacent_tray_filled is true or across_cm > 12.0).",
            "couple_turn_cw": "Counter-moving two-hand yaw couple (left +y, right -y) to rotate a +yaw slab clockwise in place (use when yaw_deg > +10 deg).",
            "couple_turn_ccw": "Counter-moving two-hand yaw couple (left -y, right +y) to rotate a -yaw slab counter-clockwise in place (use when yaw_deg < -10 deg).",
            "square_push": "Two-hand symmetric push of the near face against the far wall to seat a lined-up batt that is 1-4 cm too close (-4.5 <= across_cm <= -1.0, |along_cm| <= 3, |yaw_deg| <= 4) without wedging diagonally.",
            "scoop_lift_slide": "Open-finger under-edge cup, lift 2.5 cm off high-friction timber, and slide (use when recent_sweeps stalled or edge is snagged on timber).",
            "top_taps": "Quick vertical palm taps on top of the batt to settle corners after a couple turn or slide (use when nearly aligned with small residual error; do NOT pat/press before squaring the near edge).",
            "finish_press": "Press the aligned batt into the cavity (use ONLY when ready_to_press is true).",
            "recover_hover": "Lift arms back to hover pose to recover from a guard or jam.",
            "abort": "Stop and retreat home immediately on visual hazard, snag, or repeated unrecoverable aborts.",
        }
        level_descriptions = {
            "very_poor": "Far from cavity or large yaw error.",
            "poor": "Clearly misaligned; needs multiple sweeps.",
            "fair": "Partially aligned; moderate offset remains.",
            "good": "Close to aligned; 1-2 fine sweeps left.",
            "ready": "Aligned within ready_to_press tolerances.",
        }

        questions = [
            {
                "type": "choice",
                "name": "next_skill",
                "instructions": (
                    "Select the best next skill for placing the insulation slab into the target cavity. "
                    "Avoid two recorded human failure modes: "
                    "(1) booth_29 (un_squared_near_rail_bulge): pressing or patting on top before squaring the near edge "
                    "leaves the batt bulged/proud on the near rail — use square_push first when lined up but 1-4 cm too close; "
                    "(2) booth_31 (crooked_drop_near_rail_jam): dropping or pushing a crooked batt (|yaw_deg| > 10 deg) "
                    "causes a diagonal near-rail jam — use couple_turn_cw/couple_turn_ccw first to straighten yaw."
                ),
                "choices": [{"value": c, "description": choice_descriptions.get(c, c)} for c in choices],
            },
            {
                "type": "predicate",
                "name": "use_stochastic_sample",
                "instructions": "Return true ONLY if recent_sweeps has >= 2 sweeps that each made < 0.5 cm progress (stalled); otherwise return false.",
            },
            {
                "type": "predicate",
                "name": "visual_hazard_or_snag",
                "instructions": "Is there a visual hazard, collision risk, human interference, or slab snag that requires aborting?",
            },
            {
                "type": "score",
                "name": "alignment_quality",
                "instructions": "Rate the current slab alignment quality relative to the target cavity.",
                "levels": [{"label": lv, "description": level_descriptions.get(lv, lv)} for lv in ALIGNMENT_SCALE],
            },
        ]

        return {
            "model": self.model,
            "input": [{"role": "user", "content": input_items}] if image_data_url else json.dumps(evidence, separators=(",", ":")),
            "questions": questions,
        }

    def _call_api(self, payload: Mapping[str, Any], api_key: str) -> Mapping[str, Any]:
        # Prefer the official openai SDK if installed and it exposes client.decisions.
        try:
            import openai  # type: ignore

            client = openai.OpenAI(api_key=api_key, timeout=self.timeout_s)
            if hasattr(client, "decisions") and hasattr(client.decisions, "create"):
                resp = client.decisions.create(**payload)
                if hasattr(resp, "model_dump"):
                    return resp.model_dump()
                if isinstance(resp, Mapping):
                    return resp
                return json.loads(json.dumps(resp, default=lambda o: getattr(o, "__dict__", str(o))))
        except ImportError:
            pass

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw)

    @staticmethod
    def _extract_answers(resp: Mapping[str, Any]) -> dict[str, Any]:
        for container_key in ("decisions", "results", "answers", "outputs"):
            container = resp.get(container_key)
            if isinstance(container, Mapping):
                return dict(container)
            if isinstance(container, list):
                out: dict[str, Any] = {}
                for item in container:
                    if isinstance(item, Mapping):
                        qid = item.get("id") or item.get("question_id") or item.get("name")
                        if qid:
                            out[str(qid)] = item
                if out:
                    return out
        return dict(resp)

    @staticmethod
    def _parse_choice(entry: Any, valid_choices: Sequence[str]) -> tuple[str | None, float]:
        if isinstance(entry, str):
            return (entry if entry in valid_choices else None), 1.0
        if not isinstance(entry, Mapping):
            return None, 0.0

        probs = entry.get("probabilities") or entry.get("probs") or entry.get("distribution")
        chosen = entry.get("choice") or entry.get("value") or entry.get("answer") or entry.get("label")
        conf = entry.get("probability")
        if conf is None:
            conf = entry.get("confidence", entry.get("prob"))

        if isinstance(probs, Mapping) and probs:
            if chosen is None:
                chosen = max(probs.items(), key=lambda kv: float(kv[1]))[0]
            if conf is None and chosen in probs:
                conf = probs[chosen]

        if chosen not in valid_choices:
            return None, 0.0
        return str(chosen), float(conf) if conf is not None else 0.0

    @staticmethod
    def _parse_predicate(entry: Any) -> tuple[bool, float]:
        if isinstance(entry, bool):
            return entry, 1.0 if entry else 0.0
        if isinstance(entry, (int, float)):
            p = float(entry)
            return p >= 0.5, p
        if not isinstance(entry, Mapping):
            return False, 0.0

        prob = entry.get("probability")
        if prob is None:
            prob = entry.get("prob", entry.get("true_probability", entry.get("score")))
        val = entry.get("value")
        if val is None:
            val = entry.get("answer")

        if prob is not None:
            p = float(prob)
            return (bool(val) if isinstance(val, bool) else p >= 0.5), p
        if isinstance(val, bool):
            return val, 1.0 if val else 0.0
        return False, 0.0

    @staticmethod
    def _parse_score(entry: Any, fallback_quality: str) -> str:
        if isinstance(entry, str) and entry in ALIGNMENT_SCALE:
            return entry
        if isinstance(entry, Mapping):
            for key in ("level", "label", "value", "choice", "answer"):
                val = entry.get(key)
                if isinstance(val, str) and val in ALIGNMENT_SCALE:
                    return val
            score = entry.get("score")
            if isinstance(score, (int, float)):
                idx = min(len(ALIGNMENT_SCALE) - 1, max(0, int(round(float(score) * (len(ALIGNMENT_SCALE) - 1)))))
                return ALIGNMENT_SCALE[idx]
        return fallback_quality

    def route(self, state: Mapping[str, Any]) -> RouteDecision:
        along_cm = float(state.get("along_cm", 0.0))
        across_cm = float(state.get("across_cm", 0.0))
        yaw_deg = float(state.get("yaw_deg", 0.0))
        ready_to_press = bool(state.get("ready_to_press", False))
        consecutive_aborts = int(state.get("consecutive_aborts", 0))

        # Hard deterministic abort guard before even spending an API round-trip.
        if consecutive_aborts >= 3:
            return RouteDecision(
                skill="abort",
                use_stochastic_sample=False,
                visual_hazard_prob=0.0,
                alignment_quality=_estimate_alignment_quality(along_cm, across_cm, yaw_deg, ready_to_press),
                confidence=1.0,
                source="heuristic",
                reason=f"safety override: consecutive_aborts={consecutive_aborts} >= 3",
            )

        api_key = self._resolve_api_key()
        if not api_key:
            return self._fallback_decision(state, "OPENAI_API_KEY unset")

        payload = self._build_payload(state)
        try:
            raw_resp = self._call_api(payload, api_key)
        except Exception as exc:
            return self._fallback_decision(state, f"decisions API error ({type(exc).__name__}: {exc})")

        valid_choices = _dedupe_preserve_order(list(self.available_skills) + list(TERMINAL_AND_RECOVERY_SKILLS))
        answers = self._extract_answers(raw_resp)

        chosen_skill, confidence = self._parse_choice(answers.get("next_skill"), valid_choices)
        use_sample, _ = self._parse_predicate(answers.get("use_stochastic_sample"))
        _, hazard_prob = self._parse_predicate(answers.get("visual_hazard_or_snag"))
        fallback_quality = _estimate_alignment_quality(along_cm, across_cm, yaw_deg, ready_to_press)
        quality = self._parse_score(answers.get("alignment_quality"), fallback_quality)

        # Hard safety override: visual hazard probability > 0.8 forces abort.
        if hazard_prob > 0.8:
            return RouteDecision(
                skill="abort",
                use_stochastic_sample=False,
                visual_hazard_prob=hazard_prob,
                alignment_quality=quality,
                confidence=max(confidence, hazard_prob),
                source="decisions",
                reason=f"safety override: visual_hazard_prob={hazard_prob:.2f} > 0.80",
            )

        # Low-confidence or invalid choice falls back to heuristic.
        if chosen_skill is None or confidence < self.min_confidence:
            return self._fallback_decision(
                state,
                f"decisions confidence {confidence:.2f} < {self.min_confidence:.2f} (skill={chosen_skill})",
            )

        # Hard geometric safety override on finish_press.
        if chosen_skill == "finish_press" and not _within_finish_press_safety_window(along_cm, across_cm, yaw_deg):
            return self._fallback_decision(
                state,
                f"safety override: finish_press rejected at along={along_cm:+.1f}cm, across={across_cm:+.1f}cm, yaw={yaw_deg:+.1f}deg",
            )

        return RouteDecision(
            skill=chosen_skill,
            use_stochastic_sample=bool(use_sample),
            visual_hazard_prob=float(hazard_prob),
            alignment_quality=quality,
            confidence=float(confidence),
            source="decisions",
            reason=f"gpt-6-luna decision (p={confidence:.2f}, hazard={hazard_prob:.2f})",
        )

    def route_async(
        self,
        state: Mapping[str, Any],
        hold_fn: Callable[[float], Any] | None = None,
        timeout_s: float | None = None,
    ) -> RouteDecision:
        """Run ``route(state)`` in a daemon thread while pulsing ``hold_fn(0.05)`` so Player stays Ctrl-C responsive."""
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        done = threading.Event()
        box: dict[str, Any] = {}

        def _worker() -> None:
            try:
                box["decision"] = self.route(state)
            except Exception as exc:
                box["error"] = exc
            finally:
                done.set()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        deadline = time.monotonic() + max(0.0, limit)
        while not done.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            step = min(0.05, remaining)
            if hold_fn is not None:
                hold_fn(step)
            else:
                done.wait(timeout=step)

        if done.is_set() and "decision" in box:
            return box["decision"]
        if done.is_set() and "error" in box:
            exc = box["error"]
            return self._fallback_decision(state, f"async router error ({type(exc).__name__}: {exc})")
        return self._fallback_decision(state, f"decisions API timed out after {limit:.2f}s")


def build_router(
    cfg: Mapping[str, Any],
    available_skills: Sequence[str] | None = None,
) -> HeuristicRouter | OpenAIDecisionsRouter | None:
    """Build a skill router from ``cfg['router']``.

    Accepts ``"decisions"``, ``"heuristic"``, ``"none"``, ``None``, or a config dict like
    ``{"mode": "decisions", "timeout_s": 1.0, "model": "gpt-6-luna", "image_file": ...}``.
    """
    spec = cfg.get("router", "heuristic")
    if spec is None or spec is False:
        return None

    if isinstance(spec, str):
        mode = spec.strip().lower()
        opts: Mapping[str, Any] = {}
    elif isinstance(spec, Mapping):
        mode = str(spec.get("mode", "heuristic")).strip().lower()
        opts = spec
    else:
        raise ValueError(f"Unsupported router config: {spec!r}")

    if mode in {"none", "off", "disabled", ""}:
        return None
    if mode == "heuristic":
        return HeuristicRouter(available_skills=available_skills)
    if mode == "decisions":
        return OpenAIDecisionsRouter(
            available_skills=available_skills,
            model=str(opts.get("model", DEFAULT_MODEL)),
            timeout_s=float(opts.get("timeout_s", DEFAULT_TIMEOUT_S)),
            api_key=opts.get("api_key"),
            base_url=str(opts.get("base_url", DEFAULT_BASE_URL)),
            image_file=opts.get("image_file", cfg.get("image_file")),
            image_max_age_s=float(opts.get("image_max_age_s", 5.0)),
            min_confidence=float(opts.get("min_confidence", 0.5)),
        )
    raise ValueError(f"Unknown router mode: {mode!r}")

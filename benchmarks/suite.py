"""Deterministic 5-Primitive Statistical Benchmark Suite + S01-S21 Rig-Card Settings.

Every generated or named starting pose is verified to satisfy
``corner_overhang_cm(along, across, yaw) <= STAND_CLEAR_CM (10.0 cm)``
for a 20 cm Unitree G1 pelvis standoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sim.panel_scene import SLAB_TRAY_FRICTION
import slab_policy

STAND_CLEAR_CM = 10.0
SEATED_MAX_EDGE_CM = 2.5
DEFAULT_PRIMITIVE_SEED = 2026
DEFAULT_PER_CATEGORY = 15


@dataclass(frozen=True)
class CurriculumSetting:
    setting_id: str
    code: str
    along_cm: float
    across_cm: float
    yaw_deg: float
    rig_setup: str
    friction: float | None = None  # None -> use CLI --friction (SLAB_TRAY_FRICTION)
    filled_tray: bool = False


@dataclass(frozen=True)
class CurriculumGroup:
    group_id: str
    tier_id: str
    name: str
    description: str
    settings: tuple[CurriculumSetting, ...]
    max_edge_pass_cm: float = SEATED_MAX_EDGE_CM
    require_zero_aborts: bool = False
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrimitiveCategorySpec:
    primitive_id: str  # e.g. "P1"
    category_name: str  # e.g. "P1_push_down"
    short_title: str
    description: str
    pose_bounds: str
    seed_offset: int
    aliases: tuple[str, ...] = ()


def corner_overhang_cm(along_cm: float, across_cm: float, yaw_deg: float) -> float:
    """Nearest-corner overhang beyond tray1's outer near edge (cm; positive = toward robot)."""
    yaw = np.radians(yaw_deg)
    nearest_y = (
        slab_policy.TARGET[1]
        + across_cm / 100.0
        - slab_policy.SLAB[0] * abs(np.sin(yaw))
        - slab_policy.SLAB[1] * abs(np.cos(yaw))
    )
    return float((-slab_policy.HALF_BLOCK - nearest_y) * 100.0)


# ---------------------------------------------------------------------------
# Named 21-Setting Physical Rig-Card Curriculum (S01-S21, Groups A-G)
# ---------------------------------------------------------------------------

CURRICULUM_GROUPS: tuple[CurriculumGroup, ...] = (
    CurriculumGroup(
        group_id="A",
        tier_id="L1",
        name="Group A: Pure Insertion & Wedging",
        description="Press sanity check, diagonal-wedging trap, and 1.0 cm along-cliff boundary",
        settings=(
            CurriculumSetting(
                "S01",
                "A_press_center",
                0.0,
                -1.2,
                0.8,
                "Ready press mark (0, -1.2 cm, +0.8 deg): near edge perched ~1.4 cm proud on rail — requires real 20 N press to seat flush.",
            ),
            CurriculumSetting(
                "S02",
                "A_wedge_trap",
                0.0,
                -3.0,
                0.0,
                "Near mark (-3 cm): batt centered along tray, shifted 3 cm toward robot (diagonal-wedging trap).",
            ),
            CurriculumSetting(
                "S03",
                "A_along_cliff",
                1.0,
                -1.5,
                1.5,
                "Cliff mark (+1 cm right, -1.5 cm near, +1.5 deg): exact 1.0 cm along-cliff boundary.",
            ),
        ),
        max_edge_pass_cm=2.0,
        require_zero_aborts=True,
        aliases=("L1_PRESS_READY", "GROUP_A", "A_PRESS"),
    ),
    CurriculumGroup(
        group_id="B",
        tier_id="L2",
        name="Group B: Pure Back Pull",
        description="Pure back offsets (along=0, yaw=0) testing pull-back over timber friction",
        settings=(
            CurriculumSetting(
                "S04",
                "B_pull_3cm",
                0.0,
                3.0,
                0.0,
                "Back +3 cm mark: centered along tray, 0 deg, shifted 3 cm away from robot onto far rail.",
            ),
            CurriculumSetting(
                "S05",
                "B_pull_6cm",
                0.0,
                6.0,
                0.0,
                "Back +6 cm mark: centered along tray, 0 deg, shifted 6 cm away from robot.",
            ),
            CurriculumSetting(
                "S06",
                "B_pull_10cm",
                0.0,
                10.0,
                0.0,
                "Back +10 cm mark: centered along tray, 0 deg, deep 10 cm back near far reach limit.",
            ),
        ),
        aliases=("L2_PULL_BACK", "GROUP_B", "B_PULL"),
    ),
    CurriculumGroup(
        group_id="C",
        tier_id="L3",
        name="Group C: Pure Front Push",
        description="Pure near offsets (along=0, yaw=0) up to max safe overhang (STAND_CLEAR=10 cm)",
        settings=(
            CurriculumSetting(
                "S07",
                "C_push_5cm",
                0.0,
                -5.0,
                0.0,
                "Near -5 cm mark: centered along tray, 0 deg, near edge flush with outer near rail.",
            ),
            CurriculumSetting(
                "S08",
                "C_push_8cm",
                0.0,
                -8.0,
                0.0,
                "Near -8 cm mark: centered along tray, 0 deg, overhanging 3 cm past outer near rail.",
            ),
            CurriculumSetting(
                "S09",
                "C_push_10cm",
                0.0,
                -10.0,
                0.0,
                "Near -10 cm mark: centered along tray, 0 deg, overhanging 5 cm past outer near rail.",
            ),
        ),
        aliases=("L3_PUSH_FORWARD", "GROUP_C", "C_PUSH"),
    ),
    CurriculumGroup(
        group_id="D",
        tier_id="L4",
        name="Group D: Pure Yaw Turn",
        description="Pure yaw skews (along=0) testing mild to hard CW/CCW turning without crooked jams",
        settings=(
            CurriculumSetting(
                "S10",
                "D_yaw_cw_6",
                0.0,
                -1.5,
                6.0,
                "Yaw +6 deg mark: centered along tray, -1.5 cm near, angled +6 deg CCW (needs CW turn).",
            ),
            CurriculumSetting(
                "S11",
                "D_yaw_ccw_11",
                0.0,
                -1.5,
                -11.0,
                "Yaw -11 deg mark: centered along tray, -1.5 cm near, angled -11 deg CW (couple_turn_ccw).",
            ),
            CurriculumSetting(
                "S12",
                "D_yaw_cw_16",
                0.0,
                1.0,
                16.0,
                "Yaw +16 deg mark: centered along tray, +1.0 cm back (overhang 9.7 cm <= 10 cm), angled +16 deg.",
            ),
        ),
        aliases=("L4_YAW_TURN", "GROUP_D", "D_YAW"),
    ),
    CurriculumGroup(
        group_id="E",
        tier_id="L5",
        name="Group E: Pure Along-Tray Slide",
        description="Pure lateral offsets (across=-1.5 cm, yaw=0) testing left/right symmetry to <= 1.0 cm cliff",
        settings=(
            CurriculumSetting(
                "S13",
                "E_along_r4",
                4.0,
                -1.5,
                0.0,
                "Along +4 cm right mark: 4 cm to robot's right, -1.5 cm near, 0 deg.",
            ),
            CurriculumSetting(
                "S14",
                "E_along_l7",
                -7.0,
                -1.5,
                0.0,
                "Along -7 cm left mark: 7 cm to robot's left, -1.5 cm near, 0 deg (symmetry check).",
            ),
            CurriculumSetting(
                "S15",
                "E_along_r11",
                11.0,
                -1.5,
                0.0,
                "Along +11 cm right mark: 11 cm to robot's right (past end rail), -1.5 cm near, 0 deg.",
            ),
        ),
        aliases=("L5_ALONG_SLIDE", "GROUP_E", "E_ALONG"),
    ),
    CurriculumGroup(
        group_id="F",
        tier_id="L6",
        name="Group F: Compound 3-DOF & Human Demo Matches",
        description="Multi-DOF compound starts including kneeling human demo booth_24 match",
        settings=(
            CurriculumSetting(
                "S16",
                "F_human_booth24",
                -4.5,
                3.6,
                -10.0,
                "booth_24 mark: 4.5 cm left, +3.6 cm back, -10 deg (kneeling human demo match).",
            ),
            CurriculumSetting(
                "S17",
                "F_near_diag",
                4.0,
                -2.5,
                12.0,
                "Near+CW mark: 4 cm right, -2.5 cm near (overhang 9.5 cm <= 10 cm), +12 deg.",
            ),
            CurriculumSetting(
                "S18",
                "F_back_diag",
                -5.0,
                6.0,
                -12.0,
                "Back+CCW mark: 5 cm left, +6 cm back, -12 deg (compound back + CCW + lateral).",
            ),
        ),
        aliases=("L6_COMPOUND_HARD", "GROUP_F", "F_COMPOUND"),
    ),
    CurriculumGroup(
        group_id="G",
        tier_id="L7",
        name="Group G: Stress & Scenario 2",
        description="High-friction timber stress test and Scenario 2 seam bridge over filled tray 2",
        settings=(
            CurriculumSetting(
                "S19",
                "G_high_mu",
                3.0,
                -4.5,
                10.0,
                "High-mu mark (mu=1.50): 3 cm right, -4.5 cm near (overhang 9.6 cm <= 10 cm), +10 deg.",
                friction=1.50,
            ),
            CurriculumSetting(
                "S20",
                "G_seam_s2",
                0.0,
                13.0,
                3.0,
                "Scenario 2 seam mark (mu=1.30, tray 2 filled): centered along, +13 cm back across seam, +3 deg.",
                friction=1.30,
                filled_tray=True,
            ),
            CurriculumSetting(
                "S21",
                "G_flat_bridge",
                0.0,
                28.0,
                0.0,
                "Flat bridge mark (0, +28 cm, 0 deg): batt lies completely flat halfway across both trays spanning the center seam.",
                friction=1.30,
            ),
        ),
        aliases=("L7_SEAM_BRIDGE", "L7_STRESS_SEAM", "GROUP_G", "G_STRESS"),
    ),
)


# ---------------------------------------------------------------------------
# 5-Primitive Statistical Benchmark Suite (P1-P5 x N deterministic starts)
# ---------------------------------------------------------------------------

PRIMITIVE_SPECS: tuple[PrimitiveCategorySpec, ...] = (
    PrimitiveCategorySpec(
        primitive_id="P1",
        category_name="P1_push_down",
        short_title="Push Down & Wedging",
        description="Slab lined up over cavity with proud near-edge / wedging starts (none self-seat on gravity)",
        pose_bounds="along ∈ [-1.0, +1.0] cm, across ∈ [-3.0, -0.8] cm, yaw ∈ [-2.0°, +2.0°]",
        seed_offset=101,
        aliases=("P1", "P1_PUSH_DOWN", "PUSH_DOWN"),
    ),
    PrimitiveCategorySpec(
        primitive_id="P2",
        category_name="P2_pull",
        short_title="Back Pull & Seam Bridge",
        description="Slab shifted back onto far rail (+2.5..+12 cm) plus 2-3 flat halfway-bridge starts (+24..+28 cm)",
        pose_bounds="along ∈ [-2.0, +2.0] cm, across ∈ [+2.5, +12.0] ∪ [+24, +28] cm, yaw ∈ [-3.0°, +3.0°]",
        seed_offset=202,
        aliases=("P2", "P2_PULL", "PULL"),
    ),
    PrimitiveCategorySpec(
        primitive_id="P3",
        category_name="P3_turn_align",
        short_title="Yaw Turn & Align",
        description="Slab rotated CW & CCW on rails (|yaw| 5°-16°), all verified overhang <= 10.0 cm",
        pose_bounds="along ∈ [-3.0, +3.0] cm, across ∈ [-2.5, +2.5] cm, |yaw| ∈ [5°, 16°] CW & CCW",
        seed_offset=303,
        aliases=("P3", "P3_TURN_ALIGN", "TURN_ALIGN"),
    ),
    PrimitiveCategorySpec(
        primitive_id="P4",
        category_name="P4_turn_and_push",
        short_title="Turn + Front Push",
        description="Slab rotated CW & CCW AND shifted toward robot, all verified overhang <= 10.0 cm",
        pose_bounds="along ∈ [-4.0, +4.0] cm, across ∈ [-8.5, -3.0] cm, |yaw| ∈ [6°, 15°] CW & CCW",
        seed_offset=404,
        aliases=("P4", "P4_TURN_AND_PUSH", "TURN_AND_PUSH"),
    ),
    PrimitiveCategorySpec(
        primitive_id="P5",
        category_name="P5_turn_pull_push",
        short_title="Compound Turn + Pull + Slide",
        description="Full 3-DOF compound starts across all 4 (along, yaw) sign quadrants, overhang <= 10.0 cm",
        pose_bounds="|along| ∈ [2.0, 8.0] cm, across ∈ [+3.0, +10.0] cm, |yaw| ∈ [6°, 15°] CW & CCW",
        seed_offset=505,
        aliases=("P5", "P5_TURN_PULL_PUSH", "TURN_PULL_PUSH"),
    ),
)


def _round_pose(along: float, across: float, yaw: float) -> tuple[float, float, float]:
    return round(float(along), 1), round(float(across), 1), round(float(yaw), 1)


def _generate_p1_push_down(n: int, rng: np.random.Generator) -> list[CurriculumSetting]:
    """Generate N proud / wedging-trap starts that never trivially self-seat on gravity."""
    settings: list[CurriculumSetting] = []
    # Stratified across bands: mix of wedging traps (-3.0..-1.8) and near-edge-up proud starts (-1.8..-0.8)
    edges = np.linspace(-3.0, -0.8, n + 1)
    # Shuffle band order deterministically so small N (e.g. N=1,2) still sees representative proud starts
    order = rng.permutation(n)
    for i in range(n):
        b = int(order[i])
        lo, hi = float(edges[b]), float(edges[b + 1])
        for _ in range(500):
            across = float(rng.uniform(lo, hi))
            along = float(rng.uniform(-1.0, 1.0))
            yaw = float(rng.uniform(-2.0, 2.0))
            along, across, yaw = _round_pose(along, across, yaw)
            # Guard against trivial gravity self-seating when across is close to -0.8 cm:
            # verified in MuJoCo: across <= -1.1 always catches on the near rail; for across > -1.1,
            # require |yaw| >= 1.0 deg so a corner perches proud on the rail rather than dropping straight in.
            if across > -1.1 and abs(yaw) < 1.0:
                continue
            if corner_overhang_cm(along, across, yaw) <= STAND_CLEAR_CM:
                break
        else:
            along, across, yaw = 0.0, -1.5, 1.0

        kind = "wedge-trap" if across <= -2.0 else "proud-near-edge"
        settings.append(
            CurriculumSetting(
                setting_id=f"P1_{i + 1:02d}",
                code=f"P1_push_down_{i + 1:02d}",
                along_cm=along,
                across_cm=across,
                yaw_deg=yaw,
                rig_setup=f"P1 {kind}: ({along:+.1f} cm, {across:+.1f} cm, {yaw:+.1f} deg)",
            )
        )
    return settings


def _generate_p2_pull(n: int, rng: np.random.Generator) -> list[CurriculumSetting]:
    """Generate N back-pull starts (+2.5..+12.0 cm) plus 2-3 flat halfway-bridge starts (+24..+28 cm)."""
    if n >= 14:
        n_bridge = 3
    elif n >= 8:
        n_bridge = 2
    elif n >= 5:
        n_bridge = 1
    else:
        n_bridge = 0
    n_pull = n - n_bridge

    settings: list[CurriculumSetting] = []
    # Stratified normal back-pull starts across [+2.5, +12.0] cm
    if n_pull > 0:
        pull_edges = np.linspace(2.5, 12.0, n_pull + 1)
        order = rng.permutation(n_pull)
        for i in range(n_pull):
            b = int(order[i])
            across = float(rng.uniform(pull_edges[b], pull_edges[b + 1]))
            along = float(rng.uniform(-2.0, 2.0))
            yaw = float(rng.uniform(-3.0, 3.0))
            along, across, yaw = _round_pose(along, across, yaw)
            settings.append(
                CurriculumSetting(
                    setting_id=f"P2_{i + 1:02d}",
                    code=f"P2_pull_{i + 1:02d}",
                    along_cm=along,
                    across_cm=across,
                    yaw_deg=yaw,
                    rig_setup=f"P2 back-pull: ({along:+.1f} cm, {across:+.1f} cm, {yaw:+.1f} deg)",
                )
            )

    # Flat halfway-bridge starts across [+24.0, +28.0] cm
    if n_bridge > 0:
        bridge_edges = np.linspace(24.0, 28.0, n_bridge + 1)
        for j in range(n_bridge):
            idx = n_pull + j
            across = float(rng.uniform(bridge_edges[j], bridge_edges[j + 1]))
            along = float(rng.uniform(-2.0, 2.0))
            yaw = float(rng.uniform(-3.0, 3.0))
            along, across, yaw = _round_pose(along, across, yaw)
            settings.append(
                CurriculumSetting(
                    setting_id=f"P2_{idx + 1:02d}",
                    code=f"P2_pull_bridge_{idx + 1:02d}",
                    along_cm=along,
                    across_cm=across,
                    yaw_deg=yaw,
                    rig_setup=f"P2 flat-bridge: ({along:+.1f} cm, {across:+.1f} cm, {yaw:+.1f} deg)",
                )
            )
    return settings


def _generate_p3_turn_align(n: int, rng: np.random.Generator) -> list[CurriculumSetting]:
    """Generate N rotated starts on rails (|yaw| 5-16 deg, CW & CCW), overhang <= 10.0 cm."""
    settings: list[CurriculumSetting] = []
    yaw_edges = np.linspace(5.0, 16.0, n + 1)
    order = rng.permutation(n)
    for i in range(n):
        b = int(order[i])
        sign = 1.0 if (i % 2 == 0) else -1.0
        for _ in range(1000):
            yaw_mag = float(rng.uniform(yaw_edges[b], yaw_edges[b + 1]))
            yaw = sign * yaw_mag
            along = float(rng.uniform(-3.0, 3.0))
            across = float(rng.uniform(-2.5, 2.5))
            along, across, yaw = _round_pose(along, across, yaw)
            if corner_overhang_cm(along, across, yaw) <= STAND_CLEAR_CM:
                break
        else:
            along, across, yaw = _round_pose(0.0, 1.5, sign * 12.0)

        turn_dir = "CCW-skew" if yaw > 0 else "CW-skew"
        settings.append(
            CurriculumSetting(
                setting_id=f"P3_{i + 1:02d}",
                code=f"P3_turn_align_{i + 1:02d}",
                along_cm=along,
                across_cm=across,
                yaw_deg=yaw,
                rig_setup=f"P3 {turn_dir}: ({along:+.1f} cm, {across:+.1f} cm, {yaw:+.1f} deg)",
            )
        )
    return settings


def _generate_p4_turn_and_push(n: int, rng: np.random.Generator) -> list[CurriculumSetting]:
    """Generate N rotated + near-shifted starts (across -8.5..-3.0, |yaw| 6-15 deg, CW & CCW), overhang <= 10.0 cm."""
    settings: list[CurriculumSetting] = []
    # Stratify across in [-8.5, -3.0] while rejection-sampling |yaw| in [6.0, 15.0] for overhang <= 10.0 cm
    across_edges = np.linspace(-8.5, -3.0, n + 1)
    order = rng.permutation(n)
    for i in range(n):
        b = int(order[i])
        sign = 1.0 if (i % 2 == 0) else -1.0
        for _ in range(2000):
            across = float(rng.uniform(across_edges[b], across_edges[b + 1]))
            yaw_mag = float(rng.uniform(6.0, 15.0))
            yaw = sign * yaw_mag
            along = float(rng.uniform(-4.0, 4.0))
            along, across, yaw = _round_pose(along, across, yaw)
            if corner_overhang_cm(along, across, yaw) <= STAND_CLEAR_CM:
                break
        else:
            # Fallback guaranteed valid inside the band
            across = round(float(across_edges[b + 1]), 1)
            yaw = round(sign * 6.0, 1)
            along = 0.0

        settings.append(
            CurriculumSetting(
                setting_id=f"P4_{i + 1:02d}",
                code=f"P4_turn_push_{i + 1:02d}",
                along_cm=along,
                across_cm=across,
                yaw_deg=yaw,
                rig_setup=f"P4 turn+push: ({along:+.1f} cm, {across:+.1f} cm, {yaw:+.1f} deg)",
            )
        )
    return settings


def _generate_p5_turn_pull_push(n: int, rng: np.random.Generator) -> list[CurriculumSetting]:
    """Generate N full compound starts (across +3..+10, |along| 2..8, |yaw| 6..15 deg), overhang <= 10.0 cm."""
    settings: list[CurriculumSetting] = []
    across_edges = np.linspace(3.0, 10.0, n + 1)
    order = rng.permutation(n)
    for i in range(n):
        b = int(order[i])
        # Cycle through all 4 sign quadrants of (along, yaw)
        along_sign = 1.0 if ((i // 2) % 2 == 0) else -1.0
        yaw_sign = 1.0 if (i % 2 == 0) else -1.0
        for _ in range(1000):
            across = float(rng.uniform(across_edges[b], across_edges[b + 1]))
            along = along_sign * float(rng.uniform(2.0, 8.0))
            yaw = yaw_sign * float(rng.uniform(6.0, 15.0))
            along, across, yaw = _round_pose(along, across, yaw)
            if corner_overhang_cm(along, across, yaw) <= STAND_CLEAR_CM:
                break
        else:
            along, across, yaw = _round_pose(along_sign * 4.0, 6.0, yaw_sign * 10.0)

        settings.append(
            CurriculumSetting(
                setting_id=f"P5_{i + 1:02d}",
                code=f"P5_compound_{i + 1:02d}",
                along_cm=along,
                across_cm=across,
                yaw_deg=yaw,
                rig_setup=f"P5 compound: ({along:+.1f} cm, {across:+.1f} cm, {yaw:+.1f} deg)",
            )
        )
    return settings


_PRIMITIVE_GENERATORS = {
    "P1": _generate_p1_push_down,
    "P2": _generate_p2_pull,
    "P3": _generate_p3_turn_align,
    "P4": _generate_p4_turn_and_push,
    "P5": _generate_p5_turn_pull_push,
}


def build_primitive_suite(
    per_category: int = DEFAULT_PER_CATEGORY,
    seed: int = DEFAULT_PRIMITIVE_SEED,
    primitives_spec: str | None = None,
) -> tuple[CurriculumGroup, ...]:
    """Build deterministic 5-primitive benchmark groups (each with `per_category` starts)."""
    if per_category < 1:
        raise ValueError(f"per_category must be >= 1, got {per_category}")

    if not primitives_spec or primitives_spec.strip().lower() == "all":
        chosen_specs = list(PRIMITIVE_SPECS)
    else:
        by_alias: dict[str, PrimitiveCategorySpec] = {}
        for spec in PRIMITIVE_SPECS:
            by_alias[spec.primitive_id.upper()] = spec
            by_alias[spec.category_name.upper()] = spec
            for alias in spec.aliases:
                by_alias[alias.upper()] = spec
        chosen_specs = []
        for raw_tok in primitives_spec.split(","):
            tok = raw_tok.strip().upper()
            if not tok:
                continue
            if tok not in by_alias:
                valid = ", ".join(s.category_name for s in PRIMITIVE_SPECS)
                raise ValueError(f"Unknown primitive '{tok}'. Valid: P1..P5 or {valid}")
            spec = by_alias[tok]
            if spec not in chosen_specs:
                chosen_specs.append(spec)

    groups: list[CurriculumGroup] = []
    for spec in chosen_specs:
        rng = np.random.default_rng(seed + spec.seed_offset)
        gen = _PRIMITIVE_GENERATORS[spec.primitive_id]
        cases = tuple(gen(per_category, rng))
        # Verify STAND_CLEAR_CM invariant on every generated case
        for c in cases:
            oh = corner_overhang_cm(c.along_cm, c.across_cm, c.yaw_deg)
            if oh > STAND_CLEAR_CM + 1e-6:
                raise AssertionError(
                    f"Generated {c.setting_id} exceeds STAND_CLEAR={STAND_CLEAR_CM}cm (oh={oh:.2f}cm)"
                )
        groups.append(
            CurriculumGroup(
                group_id=spec.primitive_id,
                tier_id=spec.category_name,
                name=f"{spec.category_name}: {spec.short_title}",
                description=spec.description,
                settings=cases,
                max_edge_pass_cm=SEATED_MAX_EDGE_CM,
                require_zero_aborts=False,
                aliases=spec.aliases,
            )
        )
    return tuple(groups)


def select_primitive_cases(
    per_category: int = DEFAULT_PER_CATEGORY,
    seed: int = DEFAULT_PRIMITIVE_SEED,
    primitives_spec: str | None = None,
) -> list[tuple[CurriculumGroup, CurriculumSetting]]:
    groups = build_primitive_suite(per_category=per_category, seed=seed, primitives_spec=primitives_spec)
    return [(grp, s) for grp in groups for s in grp.settings]


def all_settings() -> list[tuple[CurriculumGroup, CurriculumSetting]]:
    return [(grp, s) for grp in CURRICULUM_GROUPS for s in grp.settings]


def select_cases(tiers_spec: str, settings_spec: str | None) -> list[tuple[CurriculumGroup, CurriculumSetting]]:
    pairs = all_settings()
    if settings_spec:
        by_id = {s.setting_id.upper(): (g, s) for g, s in pairs}
        by_code = {s.code.upper(): (g, s) for g, s in pairs}
        ordered_ids = [s.setting_id.upper() for _, s in pairs]
        selected: list[tuple[CurriculumGroup, CurriculumSetting]] = []
        seen: set[str] = set()
        for raw_tok in settings_spec.split(","):
            tok = raw_tok.strip().upper()
            if not tok:
                continue
            if "-" in tok and tok.split("-", 1)[0].strip() in by_id:
                lo, hi = [p.strip() for p in tok.split("-", 1)]
                if lo not in by_id or hi not in by_id:
                    raise ValueError(f"Unknown setting range '{tok}'. Valid IDs: {ordered_ids[0]}..{ordered_ids[-1]}")
                i0, i1 = ordered_ids.index(lo), ordered_ids.index(hi)
                if i0 > i1:
                    raise ValueError(f"Inverted setting range '{tok}'")
                for sid in ordered_ids[i0 : i1 + 1]:
                    if sid not in seen:
                        seen.add(sid)
                        selected.append(by_id[sid])
            else:
                pair = by_id.get(tok) or by_code.get(tok)
                if pair is None:
                    raise ValueError(f"Unknown setting '{tok}'. Valid IDs: {', '.join(ordered_ids)}")
                sid = pair[1].setting_id.upper()
                if sid not in seen:
                    seen.add(sid)
                    selected.append(pair)
        return selected

    if not tiers_spec or tiers_spec.strip().lower() == "all":
        return pairs

    by_group = {}
    for g in CURRICULUM_GROUPS:
        by_group[g.group_id.upper()] = g
        by_group[g.tier_id.upper()] = g
        by_group[g.name.upper()] = g
        for alias in g.aliases:
            by_group[alias.upper()] = g

    selected_groups: list[CurriculumGroup] = []
    for raw_tok in tiers_spec.split(","):
        tok = raw_tok.strip().upper()
        if not tok:
            continue
        if tok not in by_group:
            valid = ", ".join(f"{g.group_id}/{g.tier_id}" for g in CURRICULUM_GROUPS)
            raise ValueError(f"Unknown tier/group '{tok}'. Valid: {valid}, all")
        grp = by_group[tok]
        if grp not in selected_groups:
            selected_groups.append(grp)
    return [(g, s) for g in selected_groups for s in g.settings]


def _verify_all_overhangs() -> None:
    violations = []
    for grp in CURRICULUM_GROUPS:
        for s in grp.settings:
            oh = corner_overhang_cm(s.along_cm, s.across_cm, s.yaw_deg)
            if oh > STAND_CLEAR_CM + 1e-6:
                violations.append(f"{s.setting_id} ({s.code}): overhang={oh:.2f}cm > {STAND_CLEAR_CM:.1f}cm")
    if violations:
        raise AssertionError("Settings exceed G1 STAND_CLEAR=10cm: " + "; ".join(violations))


_verify_all_overhangs()


def format_rig_card_markdown(default_friction: float = SLAB_TRAY_FRICTION) -> str:
    """Print the physical tape-mark placement guide for testing all 21 settings on the real Unitree G1."""
    n_total = sum(len(g.settings) for g in CURRICULUM_GROUPS)
    lines = [
        f"### Unitree G1 Real-Rig Tape-Mark Placement Card (`S01`–`S{n_total:02d}`)",
        "",
        f"- **Standoff**: `20 cm` pelvis-to-outer-near-rail (`STAND_CLEAR <= 10.0 cm` verified for all {n_total} settings)",
        "- **Sign convention** (standing at outer long side facing tray): `+along` = robot's right, `+across` = away from robot, `+yaw` = CCW from above",
        "",
        "| Setting | Group | Name | Start `(along, across, yaw)` | Overhang | `mu` | Tray 2 | Physical Tape-Mark Setup |",
        "| --- | :---: | --- | --- | ---: | ---: | :---: | --- |",
    ]
    for grp, s in all_settings():
        mu = s.friction if s.friction is not None else default_friction
        oh = corner_overhang_cm(s.along_cm, s.across_cm, s.yaw_deg)
        start = f"({s.along_cm:+.1f} cm, {s.across_cm:+.1f} cm, {s.yaw_deg:+.1f}°)"
        t2 = "filled" if s.filled_tray else "empty"
        lines.append(
            f"| `{s.setting_id}` | `{grp.group_id}` (`{grp.tier_id}`) | `{s.code}` | {start} | "
            f"{oh:+.1f} cm | {mu:.2f} | {t2} | {s.rig_setup} |"
        )
    return "\n".join(lines)


def format_primitives_markdown(
    per_category: int = DEFAULT_PER_CATEGORY,
    seed: int = DEFAULT_PRIMITIVE_SEED,
    primitives_spec: str | None = None,
) -> str:
    """Print a summary table of the 5 primitive benchmark categories and sample deterministic poses."""
    groups = build_primitive_suite(per_category=per_category, seed=seed, primitives_spec=primitives_spec)
    total = sum(len(g.settings) for g in groups)
    spec_by_id = {s.primitive_id: s for s in PRIMITIVE_SPECS}
    lines = [
        f"### 5-Primitive Statistical Benchmark Suite (`N={per_category}`/category, `{total}` deterministic starts, `seed={seed}`)",
        "",
        f"- **Safety invariant**: All starts verified `corner_overhang <= {STAND_CLEAR_CM:.1f} cm` (`20 cm` G1 standoff)",
        "- **Sign convention**: `+along` = robot's right, `+across` = away from robot, `+yaw` = CCW from above",
        "",
        "| Category | Starts | Max Overhang | Pose Bounds | Sample Poses `(along, across, yaw)` |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for grp in groups:
        spec = spec_by_id[grp.group_id]
        max_oh = max(corner_overhang_cm(s.along_cm, s.across_cm, s.yaw_deg) for s in grp.settings)
        samples = ", ".join(
            f"`({s.along_cm:+.1f}, {s.across_cm:+.1f}, {s.yaw_deg:+.1f}°)`" for s in grp.settings[:3]
        )
        lines.append(
            f"| `{spec.category_name}` | {len(grp.settings)} | {max_oh:+.1f} cm | {spec.pose_bounds} | {samples} |"
        )
    return "\n".join(lines)

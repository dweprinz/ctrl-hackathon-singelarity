"""Full-G1 Evaluation Benchmark Suite (5-Primitive Statistical Suite + S01-S21 Rig-Card Curriculum)."""

from benchmarks.suite import (
    CURRICULUM_GROUPS,
    DEFAULT_PER_CATEGORY,
    DEFAULT_PRIMITIVE_SEED,
    PRIMITIVE_SPECS,
    SEATED_MAX_EDGE_CM,
    STAND_CLEAR_CM,
    CurriculumGroup,
    CurriculumSetting,
    PrimitiveCategorySpec,
    all_settings,
    build_primitive_suite,
    corner_overhang_cm,
    format_primitives_markdown,
    format_rig_card_markdown,
    select_cases,
    select_primitive_cases,
)

__all__ = [
    "CURRICULUM_GROUPS",
    "DEFAULT_PER_CATEGORY",
    "DEFAULT_PRIMITIVE_SEED",
    "PRIMITIVE_SPECS",
    "SEATED_MAX_EDGE_CM",
    "STAND_CLEAR_CM",
    "CurriculumGroup",
    "CurriculumSetting",
    "PrimitiveCategorySpec",
    "all_settings",
    "build_primitive_suite",
    "corner_overhang_cm",
    "format_primitives_markdown",
    "format_rig_card_markdown",
    "select_cases",
    "select_primitive_cases",
]

"""Compatibility shim forwarding to `benchmarks.runner` and `benchmarks.suite`."""

from benchmarks.runner import (  # noqa: F401
    SOFT_TRAY_SOLIMP,
    SOFT_TRAY_SOLREF,
    add_curriculum_scene,
    format_head_to_head_markdown,
    format_markdown_scorecard,
    format_primitive_scorecard,
    main,
    measure_max_edge_cm,
    run_curriculum_setting,
)
from benchmarks.suite import *  # noqa: F401, F403

if __name__ == "__main__":
    raise SystemExit(main())

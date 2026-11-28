"""Spawn ALL benchmark tasks simultaneously in a single 2D Rerun stadium grid.

Each row is one primitive category (P1_push_down .. P5_turn_pull_push) and each
column is a deterministic start (01 .. N). Every robot runs on the same
synchronized Rerun `sim_time` timeline so hitting Play shows all tasks at once.

Examples:
    # Live Rerun window with 1 robot per primitive (5 robots side-by-side):
    .venv/bin/python -m benchmarks.arena \
        --policy runs/5090_live/v3_single_tight_pull_iter125.npz \
        --per-category 1 --router heuristic --with-primitives --spawn

    # Record a 5x3 = 15-robot benchmark arena to .rrd:
    .venv/bin/python -m benchmarks.arena \
        --policy runs/5090_live/v3_single_tight_pull_iter125.npz \
        --per-category 3 --router heuristic --with-primitives \
        --out runs/rerun/benchmark_arena_15.rrd

    # Record ALL 75 benchmark tasks (5x15 stadium) into one .rrd:
    .venv/bin/python -m benchmarks.arena \
        --policy runs/5090_live/v3_single_tight_pull_iter125.npz \
        --per-category 15 --router heuristic --with-primitives \
        --out runs/rerun/benchmark_arena_75.rrd
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.runner import run_curriculum_setting
from benchmarks.suite import build_primitive_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Spawn all 5-primitive benchmark tasks together in one 2D Rerun stadium."
    )
    parser.add_argument("--policy", type=Path, required=True, help="Trained .npz or .zip policy")
    parser.add_argument("--model-dir", default=".build/palm-upload/inspire-hand-dfq")
    parser.add_argument("--primitives", nargs="+", default=None, help="Filter primitive IDs (e.g. P1 P2 P3)")
    parser.add_argument("--per-category", type=int, default=1, help="Starts per primitive category (1..20)")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic seed for suite")
    parser.add_argument("--sweeps", type=int, default=12, help="Max sweeps per episode")
    parser.add_argument("--press-passes", type=int, default=2, help="Finishing press passes when aligned")
    parser.add_argument("--press-force", type=float, default=35.0, help="Finishing press force limit (N)")
    parser.add_argument("--face", choices=("palm", "back"), default="back")
    parser.add_argument("--sweep-contact", type=float, default=-0.02)
    parser.add_argument("--max-length", type=float, default=None)
    parser.add_argument("--slab-model", default="mix", help="Slab physics model ('mix' default or 'biaxial-firm')")
    parser.add_argument("--router", choices=("none", "heuristic", "decisions"), default="none")
    parser.add_argument("--with-primitives", action="store_true")
    parser.add_argument("--fps", type=int, default=15, help="Rerun recording FPS (lower = smaller .rrd for large grids)")
    parser.add_argument("--row-spacing", type=float, default=2.6, help="Metres between primitive rows (X)")
    parser.add_argument("--col-spacing", type=float, default=2.2, help="Metres between starts in a row (Y)")
    parser.add_argument("--out", type=Path, default=REPO / "runs/rerun/benchmark_arena.rrd", help="Output .rrd path")
    parser.add_argument("--spawn", action="store_true", help="Spawn Rerun viewer live instead of saving to --out")
    args = parser.parse_args(argv)

    import json
    import g1_arms as g
    import press
    import rerun as rr
    import slab_policy
    from viz import mjrr

    groups = build_primitive_suite(per_category=args.per_category, seed=args.seed)
    want = {p.upper() for p in args.primitives} if args.primitives else None
    selected_pairs = [
        (grp, setting)
        for grp in groups
        if want is None or grp.group_id.upper() in want or grp.name.upper() in want
        for setting in grp.settings
    ]
    total = len(selected_pairs)
    if total == 0:
        raise SystemExit("No benchmark settings matched.")

    pol_path = args.policy if args.policy.is_absolute() else REPO / args.policy
    policy = slab_policy.load_policy(str(pol_path))

    cfg = press.parse(
        [
            "sweep",
            "--face", args.face,
            "--sweep-contact", str(args.sweep_contact),
            "--model-dir", args.model_dir,
            "--overpress", "0.02",
            "--inward", "0.06",
            "--force", str(args.press_force),
        ]
    )
    directory = g.model_directory(cfg.model_dir)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
    plan_checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(wrist, plan_checker, cfg)
    if layout is None:
        raise SystemExit("no clear transit layout")

    router_obj = None
    skills = None
    if args.router != "none":
        dep_dir = str(REPO / "deployment")
        if dep_dir not in sys.path:
            sys.path.insert(0, dep_dir)
        from policies.router import PRIMITIVE_SKILLS, build_router

        slab_cfg_path = REPO / "deployment/slab.json"
        slab_cfg = json.loads(slab_cfg_path.read_text()) if slab_cfg_path.is_file() else {}
        skills = {
            name: slab_policy.load_policy(str(REPO / path))
            for name, path in slab_cfg.get("skills", {}).items()
            if (REPO / path).is_file()
        }
        avail = list(skills.keys()) + (list(PRIMITIVE_SKILLS) if args.with_primitives else [])
        router_obj = build_router({"router": {"mode": args.router, "timeout_s": 3.0}}, avail)

    if not args.spawn:
        out_path = args.out if args.out.is_absolute() else REPO / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = None

    if args.spawn:
        import os
        venv_bin = str(Path(sys.executable).parent)
        if venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")

    mjrr.start(application="singelarity_benchmark_arena", out=out_path, spawn=args.spawn)
    # Use mjrr.Recorder's native side-by-side layout (y = idx * col_spacing) so
    # nothing fights Recorder's static Transform3D during streaming.
    recorder = mjrr.Recorder(fps=args.fps, scenes=total, spacing=args.col_spacing, batch=15).install()

    passed_count = 0
    for idx, (grp, setting) in enumerate(selected_pairs):
        tx = 0.0
        ty = idx * args.col_spacing
        root_name = "sim" if idx == 0 else f"sim{idx + 1}"

        print(
            f"\n[{idx + 1}/{total}] Arena #{idx + 1} ({root_name}, y={ty:.1f}m) -> "
            f"{grp.group_id}/{setting.setting_id} ({setting.along_cm:+.1f},{setting.across_cm:+.1f}cm,{setting.yaw_deg:+.1f}deg)",
            flush=True,
        )
        res = run_curriculum_setting(
            group=grp,
            setting=setting,
            policy=policy,
            cfg=cfg,
            directory=directory,
            wrist=wrist,
            hand=hand,
            plan_checker=plan_checker,
            layout=layout,
            sweeps=args.sweeps,
            press_passes=args.press_passes,
            press_force=args.press_force,
            slab_model=args.slab_model,
            router=router_obj,
            skills=skills,
            max_length=args.max_length,
            record_out=None,  # shared arena recorder captures every mj_step automatically
        )

        status = "PASS" if res["passed"] else "FAIL"
        if res["passed"]:
            passed_count += 1
        color = [34, 197, 94] if res["passed"] else [239, 68, 68]
        badge = f"{grp.group_id}/{setting.setting_id}: {status} (edge={res['max_edge_cm']:+.1f}cm, sw={res['sweeps']}, ab={res['aborts']})"
        rr.log(
            f"arena_badges/{setting.setting_id}",
            rr.Points3D([[tx + 0.35, ty, 1.45]], labels=[badge], colors=[color], radii=[0.025]),
            static=True,
        )

    recorder.finish()
    print(f"\n=== Arena Complete: {passed_count}/{total} PASS ({100.0 * passed_count / total:.0f}%) ===")
    if out_path is not None:
        print(f"View with:\n  .venv/bin/rerun {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

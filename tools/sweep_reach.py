"""How far can the arms really carry each sweep? A table from press.plan_sweep, for training.

slab_env.py and slab_mjlab.py let a sweep run as far as a reach region measured point by point
allows. The robot's arm planner (press.plan_sweep) is stricter: a whole sweep must stay solvable
and clear of the robot and the trays, so some sweeps, mostly drags on top, end early on the
robot. This plans the longest sweep (slab_policy.SWEEP) for a grid of the policy's own action
coordinates and stores the length the arms cover, so a training environment can cut each sweep
short exactly where the robot would.

    python tools/sweep_reach.py                          front stance, about 20 minutes on 22 cores
    python tools/sweep_reach.py --workers 12 --out assets/sweep_reach_front.npz
    python tools/sweep_reach.py --press=--sweep-twist-deg=0 --out slab_reach_front_both.npz
                                                         both hands at once: no waist twist towards either

Grid: the start point as the policy picks it (action[0], action[1] for the "front" stance, see
slab_policy.sweep_from_action), the heading in the tray block's frame, and the two hand heights
(a push on the side, a drag on top). Each cell holds the covered length in metres, or -1 when the
hand cannot get to the start and away again. Needs what press.py needs (the organizers' robot
model next to the repo).
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

PLANNER = {}


def prepare(model_dir, press_args=()):
    import g1_arms as g
    import press
    import slab_policy as sp

    cfg = press.parse(["sweep", *press_args])
    directory = g.model_directory(model_dir)
    checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(g.Body(directory, cfg.face), checker, cfg)
    if layout is None:
        raise SystemExit("no clear way to bring the arms over the tray with press.py's default settings")
    PLANNER.update(g=g, press=press, sp=sp, cfg=cfg, checker=checker, layout=layout,
                   hand=g.Body(directory, cfg.face, along=cfg.sweep_contact))


def start_point(sp, a0, a1):
    """slab_policy.sweep_from_action's start for the front stance."""
    x = (1 if a0 >= 0 else -1) * (sp.FRONT_NEAR + abs(a0) * (sp.FRONT_FAR - sp.FRONT_NEAR))
    nearest, farthest = sp.front_span(x)
    return x, nearest + (a1 + 1) / 2 * (farthest - nearest) - sp.HALF_BLOCK


def cell(task):
    index, a0, a1, heading, on_top = task
    p = PLANNER
    sp = p["sp"]
    x, y = start_point(sp, a0, a1)
    height = sp.DEPTH - sp.TOP_DEPTH if on_top else sp.SIDE_HEIGHT
    try:
        covered = p["press"].plan_sweep(p["hand"], p["checker"], p["cfg"], p["layout"], (x, y, height, heading, sp.SWEEP),
                                        np.random.default_rng(index))["covered"]
    except p["g"].Abort:
        covered = -1.0
    return index, covered


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=REPO / "assets" / "sweep_reach_front.npz")
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--side-steps", type=int, default=13, help="Values of |action[0]| per hand, 0..1")
    parser.add_argument("--depth-steps", type=int, default=9, help="Values of action[1], -1..1")
    parser.add_argument("--headings", type=int, default=24)
    parser.add_argument("--model-dir", help="Organizers' inspire-hand-dfq directory")
    parser.add_argument("--press", action="append", default=[], metavar="OPTION",
                        help="press.py sweep option for the planner, e.g. --press=--sweep-twist-deg=0 (repeatable)")
    args = parser.parse_args()

    side = np.linspace(0, 1, args.side_steps)
    a0 = np.concatenate([-side[::-1], side])                       # both hands; -0 and +0 are different hands
    a0[: len(side)] -= 1e-9
    a1 = np.linspace(-1, 1, args.depth_steps)
    headings = np.linspace(-np.pi, np.pi, args.headings, endpoint=False)
    tops = np.array([0, 1])
    shape = (len(a0), len(a1), len(headings), len(tops))
    tasks = [(i, a0[i0], a1[i1], headings[ih], bool(tops[it])) for i, (i0, i1, ih, it) in enumerate(np.ndindex(shape))]
    covered = np.full(len(tasks), np.nan)
    started = time.time()
    with Pool(args.workers, initializer=prepare, initargs=(args.model_dir, tuple(args.press))) as pool:
        for done, (index, value) in enumerate(pool.imap_unordered(cell, tasks, chunksize=8), start=1):
            covered[index] = value
            if done % 500 == 0:
                print(f"{done}/{len(tasks)} sweeps planned, {time.time() - started:.0f} s", flush=True)
    covered = covered.reshape(shape)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    import slab_policy as sp
    np.savez(args.out, a0=a0, a1=a1, headings=headings, on_top=tops, covered=covered, sweep=sp.SWEEP,
             stance="front", press_args=np.array(args.press, dtype=str),
             note="covered length in metres for a sweep of slab_policy.SWEEP; -1: cannot start")
    for t, label in ((0, "side pushes"), (1, "drags on top")):
        part = covered[..., t]
        print(f"{label:13s}: full length {100 * (part >= sp.SWEEP - 0.011).mean():3.0f}%, cannot start "
              f"{100 * (part < 0).mean():3.0f}%, mean covered {100 * np.clip(part, 0, None).mean():.1f} cm")
    print(f"-> {args.out} ({time.time() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

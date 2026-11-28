"""Replay a logged press run through press.py's contact guard, without the robot.

press.py stops a descent when its force estimate passes a limit. This reads a run's log
(runs/<stamp>-probe-robot.npz and .json), feeds every sample of each descent to press.Touch, the
guard the robot uses, and prints what it would have read: the largest reading while the arm was
clear of the tray, where it would have reported contact, and where it would have stopped. Use it
to check a change to the guard, or to choose --contact-force and --probe-force, against real logs.

    python tools/touch_replay.py runs/20261128T175035Z-probe-robot
    python tools/touch_replay.py RUN --reference runs/free-air-robot.json --contact-force 2.5

A log ends where the robot stopped, so "stop: not in this log" means the guard would have gone
further than the robot did. Needs the organizers' robot model next to the repo.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import g1_arms as g
import press

CLEAR = 0.035                                 # metres above the rim: higher than this is free air


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", help="A run's path without its ending (.npz and .json are read)")
    parser.add_argument("--reference", help="Free-air recording from `calibrate` (default: none)")
    parser.add_argument("--contact-force", type=float, help="Instead of the run's own setting")
    parser.add_argument("--limit", type=float, help="Force limit; default: the run's --probe-force")
    parser.add_argument("--model-dir", help="Organizers' inspire-hand-dfq directory")
    args = parser.parse_args()

    run = Path(args.run)
    log = np.load(run.with_suffix(".npz"), allow_pickle=True)
    cfg = press.parse(["probe"])
    for key, value in json.loads(run.with_suffix(".json").read_text())["settings"].items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    if args.contact_force is not None:
        cfg.contact_force = args.contact_force
    limit = cfg.probe_force if args.limit is None else args.limit
    points = json.loads(Path(args.reference).read_text())["points"] if args.reference else {}
    body = g.Body(g.model_directory(args.model_dir), cfg.face)

    print(f"{run.name}: contact above {cfg.contact_force:g} N, stop above {limit:g} N, "
          f"{'with' if points else 'without'} a free-air reference")
    for label in dict.fromkeys(log["label"]):
        if not label.startswith("press"):
            continue
        rows = log["label"] == label
        name = label.split()[1]
        side = "left" if float(name) > 0 else "right"
        gain = np.ones(17)
        gain[g.SIDES[side]] = cfg.press_gain
        reference = tuple(np.array(v) for v in points[name]) if name in points else None
        touch = press.Touch(body, cfg, side, limit, reference)
        air, stop = [], None
        for q, q_des in zip(log["q"][rows], log["q_des"][rows]):
            force, blocked = touch(q, q_des, g.KP * gain)
            height = touch.lowest(q)[0]
            if touch.zero is not None and height > CLEAR:
                air.append(force)
            if blocked and stop is None:
                stop = height
        contact = "none" if touch.contact is None else f"{100 * touch.contact:+.1f} cm"
        print(f"  {name} ({side:5s}): in free air {min(air):+.1f} to {max(air):+.1f} N | contact: {contact} | "
              f"stop: {'not in this log' if stop is None else f'{100 * stop:+.1f} cm'} | peak {touch.peak:.1f} N")
    return 0


if __name__ == "__main__":
    sys.exit(main())

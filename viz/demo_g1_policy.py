"""Run a trained sweep policy (.npz/.zip) on the full Unitree G1 in MuJoCo and record to Rerun.

Shows the actual G1 executing single-hand or mirrored two-hand sweeps via press.py, followed by
the finishing press pass when ready_to_press triggers.

    .venv/bin/python -m viz.demo_g1_policy --policy runs/5090_live/s1_iter25.npz --model-dir .build/palm-upload/inspire-hand-dfq
    .venv/bin/rerun runs/rerun/g1-policy-demo.rrd
"""

import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", type=Path, required=True, help="Trained .npz or .zip policy")
    parser.add_argument("--model-dir", default=".build/palm-upload/inspire-hand-dfq")
    parser.add_argument("--along-cm", type=float, default=14.0, help="Initial slab along offset (cm)")
    parser.add_argument("--across-cm", type=float, default=-6.0, help="Initial slab across offset (cm)")
    parser.add_argument("--yaw-deg", type=float, default=12.0, help="Initial slab yaw (deg)")
    parser.add_argument("--sweeps", type=int, default=3, help="Max policy sweeps to execute on the full G1")
    parser.add_argument("--out", type=Path, default=REPO / "runs/rerun/g1-policy-demo.rrd")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()

    from viz import mjrr
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mjrr.start(application="singelarity_g1_policy", out=None if args.spawn else args.out, spawn=args.spawn)
    recorder = mjrr.Recorder(fps=30)

    import g1_arms as g
    import press
    import slab_env
    import slab_policy

    cfg = press.parse(["sweep", "--model-dir", args.model_dir])
    directory = g.model_directory(cfg.model_dir)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
    robot = press.TrayScene(directory, cfg)
    checker = press.Checker(robot, cfg)
    layout = press.plan(wrist, checker, cfg)
    if layout is None:
        raise SystemExit("no clear transit layout for press.py")

    policy = slab_policy.load_policy(str(args.policy))
    use_hist = slab_policy.policy_obs_dim(policy) > 5
    bimanual = hasattr(policy, "layers") and policy.layers[-1][0].shape[0] >= 5
    sim = slab_env.SlabEnv("front", with_history=use_hist, bimanual=bimanual)
    sim.reset(seed=0)
    # Place slab_env at the requested demo pose so sweep transitions are physically consistent.
    yaw = np.radians(args.yaw_deg)
    off = np.array([args.along_cm / 100.0, args.across_cm / 100.0])
    sim.data.qpos[sim.slab_q:sim.slab_q + 7] = (*(slab_policy.TARGET + off), sim.on_rails + 0.01,
                                                np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    import mujoco
    mujoco.mj_forward(sim.model, sim.data)

    # Only record the full Unitree G1 TrayScene (not the internal SlabEnv state tracker).
    recorder.install()
    recorder.ignore = {id(sim.data)}

    player = g.Player(robot, wrist, speed=cfg.speed)
    rng = np.random.default_rng(0)
    player.engage()
    player.move(layout["transit"], label="transit")

    prev_pose, last_act = None, np.zeros(4, dtype=np.float32)
    for k in range(1, args.sweeps + 1):
        cur_off, cur_yaw = sim.pose()
        pose = (float(cur_off[0]), float(cur_off[1]), float(cur_yaw))
        if slab_policy.ready_to_press(cur_off, cur_yaw):
            print(f"sweep {k}: slab aligned -> ready_to_press")
            break
        hist = (np.zeros(4), np.zeros(2), 0.0) if prev_pose is None else (
            last_act, np.array(pose[:2]) - np.array(prev_pose[:2]), pose[2] - prev_pose[2])
        choice = slab_policy.decide(policy, *pose, sweeps_left=1 - (k - 1) / 10.0, history=hist)
        sweep = (choice["x"], choice["y"], choice["height_above_rim"], choice["heading"], choice["length"])
        kind = ("two-hand " if choice["bimanual"] else "") + ("drag" if choice["on_top"] else "push")
        print(f"sweep {k}: {kind} start=({sweep[0]:+.2f},{sweep[1]:+.2f}) len={sweep[4]*100:.1f}cm", flush=True)
        try:
            planner = press.plan_bimanual_sweep if choice["bimanual"] else press.plan_sweep
            planned = planner(hand, checker, cfg, layout, sweep, rng)
            res = press.run_sweep(player, hand, cfg, planned)
            print(f"  G1 executed: side={res['side']} covered={res['covered_cm']}cm stopped={res['stopped']}", flush=True)
        except g.Abort as exc:
            print(f"  G1 planner skipped: {exc}", flush=True)
        sim.step(np.asarray(choice["action"], dtype=np.float32))
        prev_pose, last_act = pose, np.asarray(choice["action"][:4], dtype=np.float32)

    player.release()
    recorder.finish()
    print(f"Recorded full-G1 demo -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

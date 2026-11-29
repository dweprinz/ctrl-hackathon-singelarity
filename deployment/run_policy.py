#!/usr/bin/env python3
"""Run a policy against the G1 (or a fake), logging every obs and action to rerun.

    uv run run_policy.py --policy wave --sim --spawn                       # no robot
    uv run run_policy.py --policy hold --iface enp2s0                      # robot: observe + log, send NOTHING
    uv run run_policy.py --policy hold --iface enp2s0 --send               # robot: actually command arms/hands
"""
import argparse
import signal
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

from g1 import G1Robot  # noqa: E402
from policies import REGISTRY  # noqa: E402


def _sigterm(signum, frame):
    raise KeyboardInterrupt  # SIGTERM (pkill) behaves like Ctrl-C: release arms, close camera, flush the .rrd footer


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=sorted(REGISTRY), default="noop")
    ap.add_argument("--sim", action="store_true", help="fake backend, no robot")
    ap.add_argument("--iface", help="NIC connected to the G1 (real backend)")
    ap.add_argument("--send", action="store_true", help="REAL ROBOT: actually publish commands. Default is observe-only.")
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--camera", choices=["none", "webcam", "realsense", "remote"], default="none")
    ap.add_argument("--lidar", action="store_true", help="log Livox Mid-360 point cloud (rt/utlidar/cloud_livox_mid360)")
    ap.add_argument("--lidar-hz", type=float, default=5.0)
    ap.add_argument("--tags", metavar="LAYOUT.json", help="ArUco layout -> localization in the frame's coordinates")
    ap.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"), help="goal pose in the tag frame (walk_to)")
    ap.add_argument("--via", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"), help="pass-through waypoint before the goal (walk_to), repeatable, in order")
    ap.add_argument("--look-at", nargs=2, type=float, metavar=("X", "Y"), help="walk_to: keep facing this world point while moving (sidestep), so the head camera keeps the tags in view")
    ap.add_argument("--walk", action="store_true", help="REAL ROBOT: allow velocity commands via LocoClient (needs --send)")
    ap.add_argument("--max-vel", nargs=3, type=float, default=(0.3, 0.2, 0.5), metavar=("VX", "VY", "VYAW"))
    ap.add_argument("--box", action="store_true", help="fit the mock-up rectangle in lidar scans (needs --lidar); becomes a localization source")
    ap.add_argument("--box-world", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"), help="box pose in the tag frame if known (else placed on first sighting)")
    ap.add_argument("--slab", action="store_true", help="slab tracking: world model (g1/worldmodel.py) fed by the head depth camera (needs camera + --tags or --box-world)")
    ap.add_argument("--extcam", metavar="HOST:PORT", help="external GM461 camera (scripts/extcam_server.py, e.g. 127.0.0.1:5700): feeds the slab world model")
    ap.add_argument("--assume-world-is-odom", action="store_true", help="DEBUG: feed odometry as the ArUco fix (walk_to without tags/camera)")
    ap.add_argument("--cam-hz", type=float, default=15.0, help="image log rate (jpeg into the .rrd)")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds, 0 = until Ctrl-C (sim default 10)")
    ap.add_argument("--spawn", action="store_true", help="open rerun viewer")
    ap.add_argument("--connect", metavar="HOST:PORT", help="stream to a remote rerun viewer")
    ap.add_argument("--save", metavar="FILE.rrd", help="default logs/<policy>_<backend>_<ts>.rrd")
    ap.add_argument("--ready-timeout", type=float, default=10.0, help="seconds to wait for first robot state")
    args = ap.parse_args()

    if not args.sim and not args.iface:
        ap.error("need --iface <nic> or --sim")
    backend = "sim" if args.sim else "dds"
    save = args.save or f"logs/{args.policy}_{backend}_{time.strftime('%Y%m%d_%H%M%S')}.rrd"
    duration = args.duration or (10.0 if args.sim else 0.0)

    import math
    goal = (args.goal[0], args.goal[1], math.radians(args.goal[2])) if args.goal else None
    if args.policy == "walk_to" and (goal is None or not (args.tags or args.assume_world_is_odom)):
        ap.error("walk_to needs --goal X Y YAW_DEG and --tags LAYOUT.json (or --assume-world-is-odom for tests)")
    if args.send:
        print("WARNING: --send will move the robot (arm_sdk + hands). Clear the area.")
        input("Enter to continue, Ctrl-C to abort... ")

    robot = G1Robot(backend=backend, iface=args.iface, send=args.send, hz=args.hz,
                    camera=args.camera, cam_hz=args.cam_hz, lidar=args.lidar, lidar_hz=args.lidar_hz,
                    walk=args.walk, tags=args.tags, goal=goal, max_vel=tuple(args.max_vel),
                    assume_world_is_odom=args.assume_world_is_odom, box_fit=args.box, slab=args.slab, extcam=args.extcam,
                    box_world=(args.box_world[0], args.box_world[1], math.radians(args.box_world[2])) if args.box_world else None,
                    save=save, spawn=args.spawn, connect=args.connect)
    policy = REGISTRY[args.policy](goal=goal, waypoints=args.via, look_at=args.look_at) if args.policy == "walk_to" else REGISTRY[args.policy]()
    obs = robot.wait_ready(args.ready_timeout)
    policy.reset(obs)
    robot.log.meta(backend=backend, iface=args.iface, send=robot.send, hz=args.hz, policy=policy.name,
                   started=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"running policy={policy.name} backend={backend} send={robot.send} hz={args.hz} -> {save}")

    t_end = time.time() + duration if duration > 0 else float("inf")
    t_report = time.time()
    try:
        while time.time() < t_end:
            t0 = time.time()
            obs = robot.observe()
            action = policy.act(obs)
            w = robot.act(action)
            if time.time() - t_report > 2.0:
                print(f"step {robot.step}  t={obs.t:6.2f}s  weight={w:.2f}  hand_data={'n' if np.isnan(obs.hand_q).all() else 'y'}")
                t_report = time.time()
            robot.sleep_to_rate(t0)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        robot.close()


if __name__ == "__main__":
    main()

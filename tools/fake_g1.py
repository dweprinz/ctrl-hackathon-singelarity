"""A stand-in for the G1 on Unitree's DDS, to try the robot side of press.py without the robot.

It runs the same MuJoCo scene as `press.py preview` and speaks the two topics press.py uses:
it publishes rt/lowstate and obeys rt/arm_sdk, including the blend weight in motor_cmd[29].q.
It listens on DDS domain 1 on the loopback interface, where Unitree's simulators live, so it can
never be mistaken for the real robot (domain 0 on the robot's network).

    python tools/fake_g1.py &                               # needs unitree_sdk2py (Python 3.10)
    python press.py pass --robot lo --domain 1 --yes

It checks the checksum of every command and reports how many arrived. It does not imitate the
robot's balance, its built-in controller's exact arm pose, or what happens when commands stop.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import g1_arms as g  # noqa: E402
import press  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-dir", help="Organizers' inspire-hand-dfq directory")
    parser.add_argument("--domain", type=int, default=1)
    parser.add_argument("--interface", default="lo")
    parser.add_argument("--seconds", type=float, default=0.0, help="Stop after this long (0 = run until killed)")
    args, scene_options = parser.parse_known_args()

    import unitree_sdk2py.core.channel as channel
    channel.ChannelConfigHasInterface = re.sub(r"<Tracing>.*?</Tracing>", "", channel.ChannelConfigHasInterface, flags=re.S)
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    cfg = press.parse(["preview"] + scene_options)
    scene = press.TrayScene(g.model_directory(args.model_dir), cfg)
    crc, latest, counts = CRC(), {}, {"commands": 0, "bad checksum": 0}

    def on_command(message):
        counts["commands"] += 1
        if crc.Crc(message) != message.crc:
            counts["bad checksum"] += 1
            return
        latest["message"], latest["stamp"] = message, time.monotonic()

    channel.ChannelFactoryInitialize(args.domain, args.interface)
    publisher = channel.ChannelPublisher("rt/lowstate", LowState_)
    publisher.Init()
    subscriber = channel.ChannelSubscriber("rt/arm_sdk", LowCmd_)
    subscriber.Init(on_command, 10)
    state = unitree_hg_msg_dds__LowState_()
    index = [g.MOTOR_INDEX[name] for name in g.JOINTS]
    print(f"stand-in robot up: DDS domain {args.domain} on {args.interface}", flush=True)

    started = next_tick = time.perf_counter()
    while not args.seconds or time.perf_counter() - started < args.seconds:
        if "message" in latest and time.monotonic() - latest["stamp"] < 0.5:
            motors = latest["message"].motor_cmd
            scene.command([motors[i].q for i in index], [motors[i].dq for i in index], [motors[i].kp for i in index],
                          [motors[i].kd for i in index], [motors[i].tau for i in index], motors[g.WEIGHT_INDEX].q)
        else:                                                    # nothing arriving: the built-in controller rules
            scene.command(g.PARK, np.zeros(17), g.KP, g.KD, np.zeros(17), 0.0)
        scene.tick()
        q, dq = scene.state()
        for slot, angle, rate in zip(index, q, dq):
            state.motor_state[slot].q, state.motor_state[slot].dq = float(angle), float(rate)
        state.tick = int((time.perf_counter() - started) * 1000)
        state.crc = crc.Crc(state)
        publisher.Write(state)
        next_tick += scene.dt
        time.sleep(max(0.0, next_tick - time.perf_counter()))
    print(f"stand-in robot done: {counts['commands']} commands, {counts['bad checksum']} with a bad checksum; "
          f"slab surface now {100 * scene.surface(cfg.inward):+.1f} cm; unwanted contacts: {sorted(scene.unwanted) or 'none'}", flush=True)


if __name__ == "__main__":
    main()

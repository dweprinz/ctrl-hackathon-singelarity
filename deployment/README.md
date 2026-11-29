# deployment

Code that runs against the real Unitree G1 (+ Inspire RH56DFQ hands). One wrapper, `G1Robot`, sits between a policy and the robot and logs every observation and action to [rerun](https://rerun.io).

```
policy.act(obs) -> Action        G1Robot.observe() -> Obs
        |                                 ^
        v                                 |
   G1Robot.act()  ---> backend (sim | dds) ---> robot
        |                                 |
        +-------- rerun (.rrd) <----------+
```

## Setup (laptop)

```bash
git submodule update --init          # pulls unitree_sdk2_python into third_party/
cd deployment
uv sync                              # python 3.10 venv: unitree_sdk2py (editable), rerun-sdk, cyclonedds 0.10.2
```

Python is pinned to 3.10 because `cyclonedds==0.10.2` (hard dep of unitree_sdk2py) only ships wheels up to 3.10.
The SDK is a submodule installed editable because its `setup.py` forgets to ship the CRC `.so` files.

## Run a policy

```bash
uv run run_policy.py --policy wave --sim --spawn              # no robot, fake backend, opens viewer
uv run run_policy.py --policy hold --iface <nic>              # robot: observe + log, sends NOTHING
uv run run_policy.py --policy hold --iface <nic> --send       # robot: actually commands arms + hands
uv run run_policy.py --policy noop --sim --camera webcam     # laptop webcam frames into the .rrd
uv run run_policy.py --policy noop --iface <nic> --camera remote     # head RealSense via PC2 streamer (see Camera)
uv run rerun logs/<file>.rrd                                  # open a recording
```

Every run writes `logs/<policy>_<backend>_<timestamp>.rrd`. On the real robot nothing is published unless `--send` is given, and `--send` asks for Enter first. The arm_sdk blend weight ramps 0 to 1 over 2 s on start and back to 0 on exit, so the built-in controller always gets the arms back.

## Layout

| path | what |
|---|---|
| `g1/types.py` | `Obs` and `Action` dataclasses, the policy contract |
| `g1/robot.py` | `G1Robot`: `wait_ready()`, `observe()`, `act()`, `close()`. Logs everything. |
| `g1/backends.py` | `SimBackend` (first-order lag, no robot) and `DdsBackend` (real) |
| `g1/camera.py` | `webcam` (opencv) and `realsense` (pyrealsense2, aligned depth) grabbers, background thread |
| `g1/logger.py` | rerun entity layout |
| `g1/joints.py` | 29-DoF joint names, arm_sdk joint order, hand motor order |
| `policies/` | `noop`, `hold`, `wave`. Add yours to `REGISTRY` in `policies/__init__.py` |
| `run_policy.py` | the loop |
| `scripts/pc2_cam_server.py` | runs on PC2, streams RealSense rgb+depth over TCP :5600 |
| `scripts/fake_robot.py` | fake G1 over real DDS on loopback: `uv run scripts/fake_robot.py lo`, then `run_policy.py --iface lo [--send]`. Checks CRC of what we send. |
| `scripts/sync_to_robot.sh` | rsync whole repo to PC2 + `uv sync` there |
| `third_party/unitree_sdk2_python` | submodule |

## Policy contract

```python
class MyPolicy:
    name = "mine"
    def reset(self, obs: Obs): ...
    def act(self, obs: Obs) -> Action | None: ...
```

`Obs` (all numpy): `t`, `q/dq/tau` (29), `quat_xyzw`, `gyro`, `accel`, `rpy`, `hand_q` (12, nan until hand service talks), `motor_temp`. `obs.arm_q` gives the 17 arm_sdk joints in action order.

`Action`: `arm_q` (17 target rad, order = `ARM_SDK_JOINTS`: L arm 7, R arm 7, waist yaw/roll/pitch), `arm_kp`/`arm_kd` (default 60/1.5, from Unitree's example), `arm_tau_ff`, `hand_q` (12 in [0,1], 0 closed 1 open, RIGHT 0-5 then LEFT 6-11, each pinky ring middle index thumb_bend thumb_rot), `weight` (arm_sdk blend), `info` (dict, logged as text). `None` fields are not sent. Return `None` from `act()` to send nothing.

## What goes over DDS (real backend)

| direction | topic | type | note |
|---|---|---|---|
| in | `rt/lowstate` | `unitree_hg.LowState_` | ~500 Hz, 29 motors + IMU |
| in | `rt/inspire/state` | `unitree_go.MotorStates_` | 12 finger motors. Needs `inspire_g1` service on PC2 |
| out | `rt/arm_sdk` | `unitree_hg.LowCmd_` | arms + waist targets, motor 29 `.q` = weight. Legs stay with built-in controller |
| out | `rt/inspire/cmd` | `unitree_go.MotorCmds_` | 12 finger targets |

Never publishes `rt/lowcmd` (that would kill balance).

Hand data only flows if the `inspire_g1` binary from [dfx_inspire_service](https://github.com/unitreerobotics/dfx_inspire_service) runs on PC2. It bridges the two USB serial ports (`/dev/ttyUSB1`, `/dev/ttyUSB2`, 115200) to DDS. Written for RH56DFX; DFQ is the same RH56 family and register map, expected to work. If `hand_data=n` stays in the console, the service is not running.

## Rerun entity paths

| path | content |
|---|---|
| `obs/joints/{q,dq,tau}/<limb>` | per limb group |
| `obs/imu/{rpy,gyro,accel,pose}` | |
| `obs/hand/{right,left}` | |
| `obs/cam/rgb`, `obs/cam/depth`, `obs/cam` | JPEG frames at `--cam-hz` (default 15), depth in mm, pinhole intrinsics |
| `act/arm_q`, `act/arm_err` | commanded target and target minus current |
| `act/hand/{right,left}` | |
| `act/weight`, `act/sent` | ramped blend weight, whether it was published |
| `act/info`, `log`, `meta` | text |

Two timelines: `t` (seconds since connect) and `wall` (unix time).

## Network

- Ethernet to the G1. Static IP on your NIC in `192.168.123.0/24`, e.g. `192.168.123.99`. Find NIC: `ip -br a`.
- Robot PC2 (Jetson): `192.168.123.164`, user `unitree`, pw `123`. `ping` it first.
- Remote viewer: on laptop `uv run rerun --port 9876`, on robot add `--connect <laptop-ip>:9876`.

## Deploy to the robot

```bash
scripts/sync_to_robot.sh                       # rsync whole repo + uv sync on PC2
ssh unitree@192.168.123.164
cd ~/hackathon/deployment && uv run run_policy.py --policy hold --iface eth0
```

Pull recordings back: `rsync -av unitree@192.168.123.164:~/hackathon/deployment/logs/ logs/`.

## Camera

Head RealSense D435i is USB on PC2, not on DDS. PC2 has no internet and no rerun, but its conda env `teleimager` has pyrealsense2 + opencv. So a tiny stdlib TCP streamer runs there and the laptop pulls frames:

```bash
# once per robot boot, on PC2 (or from laptop):
ssh unitree@192.168.123.164 'nohup ~/miniconda3/envs/teleimager/bin/python -u ~/pc2_cam_server.py > ~/pc2_cam_server.log 2>&1 &'
# laptop
uv run run_policy.py --policy noop --iface <nic> --camera remote
```

Copy a new version with `scp scripts/pc2_cam_server.py unitree@192.168.123.164:~/`. Wire format is in the script's docstring. ~10-15 Hz, JPEG rgb + PNG depth (mm) + intrinsics. Default 848x480 = full depth FOV (87x58 deg), rgb 69x42 deg; 640x480 crops both. If `pipe.start` fails for every mode after a hard kill, the camera is wedged: `dev.hardware_reset()` via pyrealsense2 (see git log) fixes it. Never `pkill -f` with a pattern that also matches the launching shell. `--camera realsense` is for running the loop on PC2 itself; `--camera webcam` for laptop-only tests.

## Robot boot checklist (what worked 28 Nov 2026)

1. Laptop NIC `enp0s20f0u2`, NetworkManager profile `g1` = `192.168.123.99/24`. `ping 192.168.123.164`.
2. Wait ~60 s after power on before expecting `rt/lowstate` (else `TimeoutError`).
3. Hands: `ssh unitree@192.168.123.164 'cd ~/DFX_inspire_service/build && echo 123 | sudo -S nohup ./inspire_g1 > ~/inspire_g1.log 2>&1 &'`. Then `rt/inspire/state` at ~100 Hz. RH56DFQ works with the DFX bridge.
4. Camera: start `pc2_cam_server.py` as above.
5. `uv run run_policy.py --policy noop --iface enp0s20f0u2 --camera remote --spawn`.

Remote sequence to balance mode (verified 28 Nov 17:23 with a live FSM readout, robot on the gantry):

| Step | Remote | FSM after |
|---|---|---|
| boot | - | 0 zero torque |
| damping | `L2+B` | 1 |
| locked stand (does NOT balance; feet on floor, rope still loaded) | `L2+Up` | 4 |
| balance / walk (`ai` mode) | `R2+A` | 802 |

`R2+X` and `R1+X` from FSM 4 do nothing; `R1+Y` gave FSM 501, which just hangs stiff. In 802, `L2+B` was ignored
(28 Nov 17:45), so the remote has no working damp from balance mode: put the gantry back on and damp from the
laptop (`LocoClient().Damp()`) before powering off. If the remote reads all zero in `rt/lowstate.wireless_remote`
it is asleep: press any button.

PC2 facts: Jetson Orin NX, JetPack 5.1.1, Python 3.8 system, conda envs `tv` (py3.10, unitree_sdk2py, rerun 0.20) and `teleimager` (py3.10, pyrealsense2, cv2, zmq). No internet. SSH key from this laptop installed. Serial: 4x FTDI on `/dev/ttyUSB0-3`, hands on USB1/USB2.

## Localization + walking (tag frame)

```bash
uv run run_policy.py --policy noop --iface <nic> --camera remote --tags config/tags_box.json --spawn      # localize only, watch world view
uv run run_policy.py --policy walk_to --iface <nic> --camera remote --tags config/tags_box.json --goal X Y YAW_DEG --walk --send
# start ~0.6 m in front of the box's right end, facing it; walk around the near-right corner to the middle of the near long side:
# --look-at keeps the head (fixed camera) on the box while sidestepping, so tags stay in view the whole way:
uv run run_policy.py --policy walk_to --iface <nic> --camera remote --tags config/tags_box.json --via 1.95 -0.55 --via 0.9 -0.55 --look-at 0.655 0.309 --goal 0.655 -0.35 90 --walk --send
uv run scripts/replay_localize.py logs/run.rrd --tags config/tags_box.json      # offline: tags + fixes over a recording's frames
```

- `g1/aruco.py`: tag detection + PnP, layout json -> torso pose in the frame's coordinates (origin, ids, sizes in `config/tags_box.json`, printable tags in `tags/`, `scripts/tag_check.py` identifies mounted tags).
- `g1/localizer.py`: 3-state EKF (x, y, yaw in the tag frame). Predict from odometry deltas (`rt/odommodestate`), process noise grows with distance/turn (sigma_d 0.10 m per m, 0.08 rad per m, 0.10 rad per rad). Update from any absolute pose + covariance: ArUco (`tag_R(dist, n)`), lidar box sightings. Chi-square gate 16.3; 4 rejections in a row re-initialises. Synthetic test: 45 s tag gap at 3 % odom drift -> 1 m error, re-locks within 2 s of the first tag.
- `g1/boxfit.py`: mock-up rectangle (1.31 x 0.6175 x 0.128 m) in a lidar scan: every dense horizontal surface, 2D clusters, min-area rectangle, size match. 6 ms/scan, 1 mm / 0.3 deg on a synthetic scene. `--box` in run_policy: fit each lidar scan; with `--box-world X Y YAW_DEG` (or after the first sighting with a tag fix) a box sighting becomes a localization measurement, so tags are only needed to seed the frame. Validated on real lidar: in `logs/yolo_footage_04.rrd` (robot standing in AI mode, 28 Nov 01:17-01:33) the mock-up sits ~1.2 m ahead; scan 1912 (t = 417 s) fits 1.31 x 0.62 m with quality 0.97, rim top 0.11 m above the torso origin. Over the whole recording 653 of 4128 scans fit at q > 0.3 (`replay_localize.py --box --no-tags`), centres within ~25 cm as the robot sways; the rest are sparse rim returns at that distance. Expect better closer in.
- Fix is paired with the odom pose from `cam_latency` (0.12 s) before arrival, see `DdsBackend.odom_at`.
- Velocity: `Action.vel = (vx, vy, vyaw)` body frame, clamped by `--max-vel` (0.3, 0.2, 0.5). Sent by a background thread via `LocoClient.Move` at 10 Hz with duration 1 s (built-in deadman), never blocks the loop. `StopMove` on close. Needs `--walk --send`.
- `policies/walk_to.py`: optional pass-through waypoints (`--via X Y`, repeatable, reached within 15 cm), then turn to face goal if far, walk with heading correction, final xy + yaw alignment, tolerance 10 cm / 8 deg.
- `--assume-world-is-odom`: debug, treats odom as the fix so walk_to runs without camera/tags (sim or fake robot).
- Loopback test of the whole chain incl. RPC: `uv run scripts/fake_robot.py lo`, then `run_policy.py --policy walk_to --iface lo --send --walk --assume-world-is-odom --goal 1 0.5 90`.

Not yet verified on hardware: odom frame/yaw semantics, `Move` behaviour in AI mode (FSM 802), real tag detections.

## Slab + fill from the depth camera (`--slab`)

`g1/slab.py`. Needs the box pose in the world (`--box-world` or placed via lidar/tags) and a localizer fix. Per depth frame (~37 ms):
depth -> points in the optical frame -> torso (URDF mount, IMU roll/pitch) -> box frame -> z offset from the rim-ring points (torso height above the rim is not known) -> 1 cm height map over the cavity (median per cell) -> slab mask = cells more than 2 cm above the cavity base.

Outputs (rerun `slab/*`, `world/box/top/*`): `fill` = slab cells / seen cells, `proud` = share of slab cells above the rim, `seen` = cavity cells with depth, `z_mean`/`z_max` above the rim, slab min-area rectangle in box frame (cx, cy, yaw, L, W), coloured cavity points in the 3D view, height-map image (blue = base, yellow = rim, red = 8 cm proud).

Synthetic render test (robot 0.45 m off the near side, 0.6 x 0.44 slab, left half 3 cm proud): z offset exact, fill 0.41 vs 0.42 truth, rectangle within 3 cm, proud share right. From one standing spot the camera sees about half the cavity (47.6 deg down, 42 deg vertical FOV); walking along the near side or two spots cover it all.

Untested on real depth: RealSense noise on matte timber and on the batt, and the rim-ring z offset with a batt lying over the rim (then `z_off_prior` from the previous frame is used when fewer than 30 rim points remain).

## Reading recordings back (for offline YOLO etc.)

```bash
uv run rerun server -d runs=logs/          # serves every .rrd in logs/ on port 51234
```
```python
from rerun.catalog import CatalogClient
ds = CatalogClient("rerun+http://localhost:51234").get_dataset(name="runs")
tbl = ds.filter_contents("obs/cam/rgb").reader(index="t").to_arrow_table()   # columns: t, wall, EncodedImage:blob (jpeg bytes)
```
Needs the `rerun-sdk[catalog]` extra, already in `pyproject.toml`.

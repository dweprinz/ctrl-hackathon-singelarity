"""Observation / action containers. Plain numpy, no SDK types leak out of the backends."""
from dataclasses import dataclass, field

import numpy as np

from .joints import ARM_SDK_JOINTS, G1_NUM_MOTOR


@dataclass
class Obs:
    t: float                      # seconds since robot connect
    q: np.ndarray                 # (29,) joint positions [rad]
    dq: np.ndarray                # (29,) joint velocities [rad/s]
    tau: np.ndarray               # (29,) estimated torques [Nm]
    quat_xyzw: np.ndarray         # (4,) pelvis IMU orientation
    gyro: np.ndarray              # (3,) [rad/s]
    accel: np.ndarray             # (3,) [m/s^2]
    rpy: np.ndarray               # (3,) [rad]
    hand_q: np.ndarray            # (12,) Inspire fingers, 0 closed .. 1 open; nan if no hand data yet
    motor_temp: np.ndarray        # (29,) [C]
    tick: int = 0
    rgb: np.ndarray | None = None      # (H,W,3) uint8, if a camera is attached
    depth: np.ndarray | None = None    # (H,W) uint16 mm, RealSense only
    lidar: np.ndarray | None = None    # (N,4) float32 x,y,z,intensity in livox_frame (head), if --lidar
    odom_xyyaw: tuple | None = None    # robot's own estimate (rt/odommodestate): x, y [m], yaw [rad] in odom frame
    odom_vel: np.ndarray | None = None # (3,) vx, vy, vyaw body frame
    world_xyyaw: tuple | None = None   # fused pose in the tag/world frame, None until a tag has been seen
    fix_fresh: bool = False            # True while the last ArUco fix is recent
    slab: dict | None = None           # newest fused slab estimate (g1/worldmodel.py): top, dx, dy, yaw, in_tray, sources, t

    @property
    def arm_q(self) -> np.ndarray:
        """Current positions of the 17 arm_sdk joints, same order as Action.arm_q."""
        return self.q[ARM_SDK_JOINTS]


@dataclass
class Action:
    """What a policy may command. Anything left None is not sent (and logged as absent)."""
    arm_q: np.ndarray | None = None          # (17,) target positions for ARM_SDK_JOINTS [rad]
    arm_kp: float | np.ndarray = 60.0
    arm_kd: float | np.ndarray = 1.5
    arm_tau_ff: np.ndarray | None = None     # (17,) feedforward torque, default 0
    hand_q: np.ndarray | None = None         # (12,) 0 closed .. 1 open, right 0-5, left 6-11
    weight: float = 1.0                      # arm_sdk blend. 1 = policy owns arms. Ramped by the robot wrapper.
    vel: tuple | None = None                 # (vx, vy, vyaw) body frame [m/s, m/s, rad/s]; walking via LocoClient
    info: dict = field(default_factory=dict) # free-form, logged as text

    @staticmethod
    def hold(obs: Obs) -> "Action":
        return Action(arm_q=obs.arm_q.copy(), hand_q=None)

    @staticmethod
    def noop() -> "Action":
        return Action()


def empty_obs() -> Obs:
    z = lambda n: np.zeros(n, dtype=np.float32)  # noqa: E731
    return Obs(t=0.0, q=z(G1_NUM_MOTOR), dq=z(G1_NUM_MOTOR), tau=z(G1_NUM_MOTOR),
               quat_xyzw=np.array([0, 0, 0, 1], dtype=np.float32), gyro=z(3), accel=np.array([0, 0, 9.81], dtype=np.float32),
               rpy=z(3), hand_q=np.full(12, np.nan, dtype=np.float32), motor_temp=z(G1_NUM_MOTOR))

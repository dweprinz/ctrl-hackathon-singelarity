"""Backends: where Obs comes from and where Action goes. Same interface for sim and real."""
import math
import threading
import time

import numpy as np

from .joints import ARM_SDK_JOINTS, ARM_SDK_WEIGHT_SLOT, G1_NUM_MOTOR
from .types import Obs, empty_obs


class Backend:
    def read(self) -> Obs | None: ...
    def send_arm(self, q, kp, kd, tau_ff, weight: float): ...
    def send_hand(self, q12): ...
    def send_vel(self, vx, vy, vyaw): ...
    def stop_walk(self): ...
    def close(self): ...


# --------------------------------------------------------------------------- sim (no robot)
class SimBackend(Backend):
    """First-order lag toward commanded targets. Enough to see the obs/act plumbing in rerun."""

    def __init__(self, hz: float = 50.0, tau_s: float = 0.15):
        self.t0 = time.time()
        self.dt = 1.0 / hz
        self.alpha = self.dt / tau_s
        self.obs = empty_obs()
        self.obs.hand_q[:] = 1.0
        self._arm_target = None
        self._hand_target = None
        self._weight = 0.0
        self._vel = np.zeros(3)
        self._odom = np.zeros(3)   # x, y, yaw
        self._t_prev = None

    def send_vel(self, vx, vy, vyaw):
        self._vel = np.array([vx, vy, vyaw], dtype=float)

    def stop_walk(self):
        self._vel[:] = 0

    def odom_at(self, wall_t: float):
        return tuple(float(v) for v in self._odom)

    def read(self) -> Obs:
        o = self.obs
        o.t = time.time() - self.t0
        dt = 0.0 if self._t_prev is None else o.t - self._t_prev
        self._t_prev = o.t
        x, y, yaw = self._odom
        vx, vy, vyaw = self._vel
        self._odom = np.array([x + dt * (vx * math.cos(yaw) - vy * math.sin(yaw)),
                               y + dt * (vx * math.sin(yaw) + vy * math.cos(yaw)), yaw + dt * vyaw])
        o.odom_xyyaw = tuple(float(v) for v in self._odom)
        o.odom_vel = self._vel.copy()
        if self._arm_target is not None:
            cur = o.q[ARM_SDK_JOINTS]
            o.q[ARM_SDK_JOINTS] = cur + self.alpha * self._weight * (self._arm_target - cur)
            o.dq[ARM_SDK_JOINTS] = (o.q[ARM_SDK_JOINTS] - cur) / self.dt
            o.tau[ARM_SDK_JOINTS] = 2.0 * (self._arm_target - o.q[ARM_SDK_JOINTS])
        if self._hand_target is not None:
            o.hand_q += self.alpha * (self._hand_target - o.hand_q)
        o.rpy[:] = [0.01 * math.sin(o.t), 0.01 * math.cos(o.t), 0.0]
        o.motor_temp[:] = 35.0
        o.tick += 1
        return o

    def send_arm(self, q, kp, kd, tau_ff, weight):
        self._arm_target = np.asarray(q, dtype=np.float32).copy()
        self._weight = weight

    def send_hand(self, q12):
        self._hand_target = np.clip(np.asarray(q12, dtype=np.float32), 0, 1)

    def close(self):
        pass


# --------------------------------------------------------------------------- real robot (DDS)
class DdsBackend(Backend):
    """rt/lowstate + rt/inspire/state in, rt/arm_sdk + rt/inspire/cmd out.

    arm_sdk keeps the built-in locomotion controller alive (it balances the legs), we only inject
    arm + waist targets. Never touches rt/lowcmd.
    """

    def __init__(self, iface: str | None, send: bool, lidar: bool = False, walk: bool = False):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_, unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(0, iface)
        self.send = send
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.obs = empty_obs()
        self.n_low = 0
        self.n_hand = 0
        self.crc = CRC()

        self.low_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.low_sub.Init(self._on_low, 10)
        self.hand_sub = ChannelSubscriber("rt/inspire/state", MotorStates_)
        self.hand_sub.Init(self._on_hand, 10)

        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        self.odom_sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
        self.odom_sub.Init(self._on_odom, 5)
        self.n_odom = 0
        self._odom = None
        self._odom_vel = None

        self._odom_hist = []           # (wall_time, (x, y, yaw)) ring, ~2 s
        self.loco = None
        self._vel_cmd = None           # latest (vx, vy, vyaw) wanted by the loop
        self._vel_stop = False
        if walk and send:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            self.loco = LocoClient(); self.loco.SetTimeout(0.5); self.loco.Init()
            self._vel_thread = threading.Thread(target=self._vel_loop, daemon=True)
            self._vel_thread.start()

        self.lidar_seq = 0
        self._lidar_taken = 0
        self._lidar = None
        if lidar:
            from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
            self.lidar_sub = ChannelSubscriber("rt/utlidar/cloud_livox_mid360", PointCloud2_)
            self.lidar_sub.Init(self._on_lidar, 2)

        self.arm_pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.arm_pub.Init()
        self.hand_pub = ChannelPublisher("rt/inspire/cmd", MotorCmds_)
        self.hand_pub.Init()

        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.hand_cmd = MotorCmds_()
        self.hand_cmd.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(12)]
        for c in self.hand_cmd.cmds:
            c.q = 1.0

    def _on_low(self, msg):
        ms = msg.motor_state
        with self.lock:
            o = self.obs
            o.t = time.time() - self.t0
            for i in range(G1_NUM_MOTOR):
                o.q[i] = ms[i].q
                o.dq[i] = ms[i].dq
                o.tau[i] = ms[i].tau_est
                o.motor_temp[i] = ms[i].temperature[0]
            imu = msg.imu_state
            w, x, y, z = imu.quaternion          # unitree order is wxyz
            o.quat_xyzw[:] = [x, y, z, w]
            o.gyro[:] = imu.gyroscope
            o.accel[:] = imu.accelerometer
            o.rpy[:] = imu.rpy
            o.tick = msg.tick
            self.n_low += 1

    def _on_hand(self, msg):
        qs = [m.q for m in msg.states]
        if len(qs) < 12:
            return
        with self.lock:
            self.obs.hand_q[:] = qs[:12]
            self.n_hand += 1

    def _on_odom(self, msg):
        p = msg.position
        yaw = msg.imu_state.rpy[2]
        now = time.time()
        with self.lock:
            self._odom = (float(p[0]), float(p[1]), float(yaw))
            self._odom_vel = np.array([msg.velocity[0], msg.velocity[1], msg.yaw_speed], dtype=np.float32)
            self._odom_hist.append((now, self._odom))
            if len(self._odom_hist) > 400:
                del self._odom_hist[:200]
            self.n_odom += 1

    def odom_at(self, wall_t: float):
        """Odometry pose closest to wall time `wall_t` (for pairing a camera frame with where the robot was)."""
        with self.lock:
            if not self._odom_hist:
                return self._odom
            return min(self._odom_hist, key=lambda e: abs(e[0] - wall_t))[1]

    def send_vel(self, vx, vy, vyaw):
        """Hand the latest wanted velocity to the RPC thread; never blocks the control loop."""
        self._vel_cmd = (float(vx), float(vy), float(vyaw))

    def _vel_loop(self, period: float = 0.1):
        """10 Hz: LocoClient.Move with duration 1 s is the built-in deadman. RPC can block up to its timeout,
        which is why this lives in its own thread. Logs RPC failures but keeps going."""
        last_sent = None
        fails = 0
        while not self._vel_stop:
            t0 = time.time()
            cmd = self._vel_cmd
            if cmd is not None:
                try:
                    code = self.loco.Move(*cmd)
                    if code not in (0, None):
                        fails += 1
                        if fails in (1, 10, 100):
                            print(f"[loco] Move returned code {code} ({fails} failures)")
                    else:
                        fails = 0
                    last_sent = cmd
                except Exception as e:
                    fails += 1
                    if fails in (1, 10, 100):
                        print(f"[loco] Move failed: {e}")
            time.sleep(max(0.0, period - (time.time() - t0)))

    def stop_walk(self):
        self._vel_cmd = None
        self._vel_stop = True
        if self.loco is not None:
            for _ in range(3):
                try:
                    self.loco.StopMove()
                    break
                except Exception as e:
                    print(f"[loco] StopMove failed: {e}")

    def _on_lidar(self, msg):
        # Livox Mid-360 via unitree: point_step 22 = x,y,z,intensity float32 + ring u16 + time float32
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        n = msg.width * msg.height
        if msg.point_step != 22 or raw.size < n * 22:
            return
        pts = raw[: n * 22].reshape(n, 22)
        xyzi = pts[:, :16].copy().view(np.float32).reshape(n, 4)
        with self.lock:
            self._lidar = xyzi
            self.lidar_seq += 1

    def take_lidar(self):
        """Latest scan if new since last call, else None."""
        with self.lock:
            if self.lidar_seq == self._lidar_taken:
                return None
            self._lidar_taken = self.lidar_seq
            return self._lidar

    def read(self) -> Obs | None:
        with self.lock:
            if self.n_low == 0:
                return None
            o = self.obs
            return Obs(t=o.t, q=o.q.copy(), dq=o.dq.copy(), tau=o.tau.copy(), quat_xyzw=o.quat_xyzw.copy(),
                       gyro=o.gyro.copy(), accel=o.accel.copy(), rpy=o.rpy.copy(), hand_q=o.hand_q.copy(),
                       motor_temp=o.motor_temp.copy(), tick=o.tick, odom_xyyaw=self._odom,
                       odom_vel=None if self._odom_vel is None else self._odom_vel.copy())

    def send_arm(self, q, kp, kd, tau_ff, weight):
        if not self.send:
            return
        kp = np.broadcast_to(np.asarray(kp, dtype=np.float32), (len(ARM_SDK_JOINTS),))
        kd = np.broadcast_to(np.asarray(kd, dtype=np.float32), (len(ARM_SDK_JOINTS),))
        tau_ff = np.zeros(len(ARM_SDK_JOINTS)) if tau_ff is None else tau_ff
        self.low_cmd.motor_cmd[ARM_SDK_WEIGHT_SLOT].q = float(np.clip(weight, 0, 1))
        for k, j in enumerate(ARM_SDK_JOINTS):
            mc = self.low_cmd.motor_cmd[j]
            mc.q = float(q[k]); mc.dq = 0.0; mc.kp = float(kp[k]); mc.kd = float(kd[k]); mc.tau = float(tau_ff[k])
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.arm_pub.Write(self.low_cmd)

    def send_hand(self, q12):
        if not self.send:
            return
        q12 = np.clip(np.asarray(q12, dtype=np.float32), 0, 1)
        for i in range(12):
            self.hand_cmd.cmds[i].q = float(q12[i])
        self.hand_pub.Write(self.hand_cmd)

    def close(self):
        self.stop_walk()
        # hand arm_sdk back to the built-in controller: weight -> 0 while holding current pose
        if self.send and self.n_low > 0:
            o = self.read()
            for w in np.linspace(self.low_cmd.motor_cmd[ARM_SDK_WEIGHT_SLOT].q, 0.0, 50):
                self.send_arm(o.arm_q, 60.0, 1.5, None, float(w))
                time.sleep(0.02)

"""Small SE(3)/SE(2) helpers. 4x4 numpy matrices, no deps."""
import math

import numpy as np


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def T(R=None, t=(0, 0, 0)):
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = t
    return M


def T_rpy(xyz, rpy):
    return T(rpy_to_R(*rpy), xyz)


def T_2d(x, y, yaw, z=0.0):
    return T(rpy_to_R(0, 0, yaw), (x, y, z))


def inv(M):
    R, t = M[:3, :3], M[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def yaw_of(M):
    return math.atan2(M[1, 0], M[0, 0])


def pose2d(M):
    return float(M[0, 3]), float(M[1, 3]), yaw_of(M)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat_xyzw(R):
    """Rotation matrix to xyzw quaternion."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    if i == 0:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    if i == 1:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]


# Fixed mounts from g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf, relative to torso_link (x fwd, y left, z up).
MID360_XYZ, MID360_RPY = (0.0002835, 0.00003, 0.428434), (math.pi, 0.05112069379091391, 0.0)   # upside down
D435_XYZ, D435_RPY = (0.0576235, 0.01753, 0.42987), (0.0, 0.8307767239493009, 0.0)              # 47.6 deg down
T_TORSO_CAM = T_rpy(D435_XYZ, D435_RPY)            # d435_link: x forward, y left, z up
# optical frame (OpenCV: x right, y down, z forward) expressed in d435_link
R_LINK_OPT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_TORSO_OPT = T_TORSO_CAM @ T(R_LINK_OPT)

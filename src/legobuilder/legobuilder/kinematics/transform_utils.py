"""Transform and rotation utilities for kinematics computations."""

import numpy as np

from geometry_msgs.msg import Point, Vector3, Quaternion, Pose, Transform, Twist


# Cross product utilities
def cross(a, b):
    """Cross product of two 3-vectors."""
    return crossmat(a) @ b


def crossmat(a):
    """Skew-symmetric cross product matrix."""
    return np.array([
        [0.0, -a[2], a[1]],
        [a[2], 0.0, -a[0]],
        [-a[1], a[0], 0.0]
    ])


# Position vectors
def pzero():
    """Zero position vector."""
    return np.zeros(3)


def pxyz(x, y, z):
    """Position vector from components."""
    return np.array([x, y, z])


# Unit axis vectors
def nx():
    return nxyz(1.0, 0.0, 0.0)


def ny():
    return nxyz(0.0, 1.0, 0.0)


def nz():
    return nxyz(0.0, 0.0, 1.0)


def nxyz(x, y, z):
    """Normalized unit vector."""
    return np.array([x, y, z]) / np.sqrt(x * x + y * y + z * z)


# Generic vectors
def vzero():
    """Zero 3-vector."""
    return np.zeros(3)


def vxyz(x, y, z):
    """3D vector from components."""
    return np.array([x, y, z])


# Rotation matrices
def Reye():
    """Identity rotation matrix."""
    return np.eye(3)


def Rotx(alpha):
    """Rotation matrix about x-axis."""
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(alpha), -np.sin(alpha)],
        [0.0, np.sin(alpha), np.cos(alpha)]
    ])


def Roty(alpha):
    """Rotation matrix about y-axis."""
    return np.array([
        [np.cos(alpha), 0.0, np.sin(alpha)],
        [0.0, 1.0, 0.0],
        [-np.sin(alpha), 0.0, np.cos(alpha)]
    ])


def Rotz(alpha):
    """Rotation matrix about z-axis."""
    return np.array([
        [np.cos(alpha), -np.sin(alpha), 0.0],
        [np.sin(alpha), np.cos(alpha), 0.0],
        [0.0, 0.0, 1.0]
    ])


def Rotn(n, alpha):
    """Rotation matrix about arbitrary axis n by angle alpha (Rodrigues)."""
    nx = crossmat(n)
    return np.eye(3) + np.sin(alpha) * nx + (1.0 - np.cos(alpha)) * nx @ nx


# Interpolation
def pmid(p0, p1):
    """Midpoint between two positions."""
    return 0.5 * (p0 + p1)


def Rmid(R0, R1):
    """Rotation midpoint."""
    return Rinter(R0, R1, 0.5)


def pinter(p0, p1, s):
    """Interpolate position: p0 + s*(p1-p0)."""
    return p0 + (p1 - p0) * s


def vinter(p0, p1, sdot):
    """Velocity for position interpolation."""
    return (p1 - p0) * sdot


def Rinter(R0, R1, s):
    """Interpolate rotation by factor s."""
    (axis, angle) = axisangle_from_R(R0.T @ R1)
    return R0 @ Rotn(axis, s * angle)


def winter(R0, R1, sdot):
    """Angular velocity for rotation interpolation."""
    (axis, angle) = axisangle_from_R(R0.T @ R1)
    return R0 @ axis * angle * sdot


# Error vectors
def ep(pd, p):
    """Position error vector."""
    return pd - p


def eR(Rd, R):
    """Rotation error vector."""
    return 0.5 * (
        cross(R[0:3, 0], Rd[0:3, 0]) +
        cross(R[0:3, 1], Rd[0:3, 1]) +
        cross(R[0:3, 2], Rd[0:3, 2])
    )


# Transform matrices (4x4)
def Teye():
    """Identity transform."""
    return np.eye(4)


def T_from_Rp(R, p):
    """Build transform from rotation and position."""
    return np.vstack((
        np.hstack((R, p.reshape((3, 1)))),
        np.array([0.0, 0.0, 0.0, 1.0])
    ))


def p_from_T(T):
    """Extract position from transform."""
    return T[0:3, 3]


def R_from_T(T):
    """Extract rotation from transform."""
    return T[0:3, 0:3]


# Quaternions (stored as [x, y, z, w])
def quateye():
    """Identity quaternion."""
    return np.array([0, 0, 0, 1])


def quat_from_xyzw(x, y, z, w):
    """Quaternion from components."""
    return np.array([x, y, z, w])


def quat_from_R(R):
    """Convert rotation matrix to quaternion."""
    A = [
        1.0 + R[0][0] + R[1][1] + R[2][2],
        1.0 + R[0][0] - R[1][1] - R[2][2],
        1.0 - R[0][0] + R[1][1] - R[2][2],
        1.0 - R[0][0] - R[1][1] + R[2][2]
    ]
    i = A.index(max(A))
    A = A[i]
    c = 0.5 / np.sqrt(A)
    if i == 0:
        q = c * np.array([R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1], A])
    elif i == 1:
        q = c * np.array([A, R[1][0] + R[0][1], R[0][2] + R[2][0], R[2][1] - R[1][2]])
    elif i == 2:
        q = c * np.array([R[1][0] + R[0][1], A, R[2][1] + R[1][2], R[0][2] - R[2][0]])
    else:
        q = c * np.array([R[0][2] + R[2][0], R[2][1] + R[1][2], A, R[1][0] - R[0][1]])
    return q


def R_from_quat(quat):
    """Convert quaternion to rotation matrix."""
    norm2 = np.inner(quat, quat)
    v = quat[0:3]
    w = quat[3]
    R = (2 / norm2) * (np.outer(v, v) + w * w * Reye() + w * crossmat(v)) - Reye()
    return R


# Axis/angle representation
def axisangle_from_R(R):
    """Extract axis and angle from rotation matrix."""
    quat = quat_from_R(R)
    v = quat[0:3]
    w = quat[3]
    n = np.sqrt(np.inner(v, v))
    angle = 2.0 * np.arctan2(n, w)
    if n == 0:
        axis = np.zeros(3)
    else:
        axis = np.array(v) / n
    return (axis, angle)


# Roll/Pitch/Yaw (extrinsic Tait-Bryan: roll-x, pitch-y, yaw-z)
def R_from_RPY(roll, pitch, yaw):
    """Rotation matrix from roll/pitch/yaw angles."""
    return Rotz(yaw) @ Roty(pitch) @ Rotx(roll)


# URDF utilities
def p_from_URDF_xyz(xyz):
    """Position from URDF xyz attribute."""
    return np.array(xyz)


def R_from_URDF_rpy(rpy):
    """Rotation from URDF rpy attribute."""
    return R_from_RPY(rpy[0], rpy[1], rpy[2])


def T_from_URDF_origin(origin):
    """Transform from URDF origin element."""
    return T_from_Rp(R_from_URDF_rpy(origin.rpy), p_from_URDF_xyz(origin.xyz))


def n_from_URDF_axis(axis):
    """Axis vector from URDF axis element."""
    return np.array(axis)


# From ROS messages
def p_from_Point(point):
    """Position from Point message."""
    return pxyz(point.x, point.y, point.z)


def p_from_Vector3(vector3):
    """Position from Vector3 message."""
    return pxyz(vector3.x, vector3.y, vector3.z)


def quat_from_Quaternion(quaternion):
    """Quaternion array from Quaternion message."""
    return np.array([quaternion.x, quaternion.y, quaternion.z, quaternion.w])


def R_from_Quaternion(quaternion):
    """Rotation matrix from Quaternion message."""
    return R_from_quat(quat_from_Quaternion(quaternion))


def T_from_Pose(pose):
    """Transform from Pose message."""
    return T_from_Rp(R_from_Quaternion(pose.orientation), p_from_Point(pose.position))


def T_from_Transform(transform):
    """Transform from Transform message."""
    return T_from_Rp(R_from_Quaternion(transform.rotation), p_from_Vector3(transform.translation))


# To ROS messages
def Point_from_p(p):
    """Point message from position."""
    return Point(x=p[0], y=p[1], z=p[2])


def Vector3_from_v(v):
    """Vector3 message from vector."""
    return Vector3(x=v[0], y=v[1], z=v[2])


def Quaternion_from_quat(quat):
    """Quaternion message from quaternion array."""
    return Quaternion(x=quat[0], y=quat[1], z=quat[2], w=quat[3])


def Quaternion_from_R(R):
    """Quaternion message from rotation matrix."""
    return Quaternion_from_quat(quat_from_R(R))


def Pose_from_Rp(R, p):
    """Pose message from rotation and position."""
    return Pose(position=Point_from_p(p), orientation=Quaternion_from_R(R))


def Pose_from_T(T):
    """Pose message from transform."""
    return Pose_from_Rp(R_from_T(T), p_from_T(T))


def Transform_from_Rp(R, p):
    """Transform message from rotation and position."""
    return Transform(translation=Vector3_from_v(p), rotation=Quaternion_from_R(R))


def Transform_from_T(T):
    """Transform message from transform matrix."""
    return Transform_from_Rp(R_from_T(T), p_from_T(T))


def Twist_from_vw(v, w):
    """Twist message from linear and angular velocity."""
    return Twist(linear=Vector3_from_v(v), angular=Vector3_from_v(w))

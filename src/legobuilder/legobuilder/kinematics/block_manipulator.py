"""
This module handles the manipulation of blocks in the lego builder system using the 
kinematics of the robotic arm. 

It handles the block based kinematics with the gripper.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from math import pi

from legobuilder.kinematics.kinematic_chain import KinematicChain, _damped_pinv
from legobuilder.kinematics.transform_utils import T_from_Rp
from legobuilder.config import (
    GRIPPER_JOINT_INDEX, GRIPPER_MOTOR_OPEN_RAD, GRIPPER_MOTOR_CLOSED_RAD, TILT_JOINT_INDICES, \
    ROLL_JOINT_INDICES, IK_MAX_ITERATIONS, IK_TOLERANCE, IK_SIM_DT, \
    Q_READY, gripper_rad_to_meters, TILT_LIMITS
)


@dataclass
class ManipulatorState:
    """
    Represents the full state of the manipulator in task-space and joint-space.
    """
    # Task-space (End-effector)
    p: Optional[np.ndarray] = None   # [x, y, z]
    v: Optional[np.ndarray] = None   # [vx, vy, vz]
    o: np.ndarray = field(default_factory=lambda: np.zeros(2))    # [tilt, roll]
    gripper_open: bool = True
    
    # Joint-space
    q: Optional[np.ndarray] = None 
    qd: Optional[np.ndarray] = None

    def get_task(self):
        if self.p is None or self.o is None:
            raise ValueError("ManipulatorState is missing required fields for task-space representation.")

        if self.o[0] < TILT_LIMITS[0] or self.o[0] > TILT_LIMITS[1]:
            raise ValueError(f"Tilt angle {self.o[0]:.2f} is out of limits {TILT_LIMITS}.")

        return np.concatenate((self.p, self.o))  # [x, y, z, tilt, roll]
    
    def __str__(self):
        return f"ManipulatorState(p={self.p}, v={self.v}, o={self.o}, gripper_open={self.gripper_open}, q={self.q}, qd={self.qd})"
    
    def copy(self):
        return ManipulatorState(
            p=self.p.copy() if self.p is not None else None,
            v=self.v.copy() if self.v is not None else None,
            o=self.o.copy() if self.o is not None else None,
            gripper_open=self.gripper_open,
            q=self.q.copy() if self.q is not None else None,
            qd=self.qd.copy() if self.qd is not None else None
        )
    
    def close_gripper(self):
        self.q[GRIPPER_JOINT_INDEX] = GRIPPER_MOTOR_CLOSED_RAD
        self.gripper_open = False
    
    def open_gripper(self):
        self.q[GRIPPER_JOINT_INDEX] = GRIPPER_MOTOR_OPEN_RAD
        self.gripper_open = True

class BlockManipulator(KinematicChain):
    """
    This class handles the manipulation of blocks in the 
    block assembler system using the kinematics of the robotic arm.
    """

    def __init__(self, node, baseframe, tipframe, expectedjointnames):
        """
        Initializes the BlockManipulator with the given kinematic chain.

        Parameters:
        chain (KinematicChain): The kinematic chain representing the robotic arm.
        """
        super().__init__(node, baseframe, tipframe, expectedjointnames)
        self.tilt_joint_indices = TILT_JOINT_INDICES
        self.roll_joint_indices = ROLL_JOINT_INDICES


    def fkin_all(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """
        Like fkin(), but returns intermediate joint positions as a dict.
        Converts gripper from motor radians to prismatic meters before FK.
        """
        q_fk = q.copy()
        q_fk[GRIPPER_JOINT_INDEX] = gripper_rad_to_meters(q[GRIPPER_JOINT_INDEX])
        return super().fkin_all(q_fk)

    def fkin(self, q: np.ndarray) -> tuple[ManipulatorState, np.ndarray, np.ndarray]:
        """
        Computes the forward kinematics for the given joint values.

        Parameters:
        q (list): A list of joint values for the robotic arm, including the gripper

        Returns:
        The state of the manipulator, including the position and orientation of the tip, and the gripper state.
        """
        gripper_state = q[GRIPPER_JOINT_INDEX]

        # Convert gripper motor radians to URDF prismatic meters for FK
        q_fk = q.copy()
        q_fk[GRIPPER_JOINT_INDEX] = gripper_rad_to_meters(gripper_state)
        ptip, _, Jv, _ = super().fkin(q_fk)
        
        # Extract theta_tilt and theta_roll from the joint states
        # Signs account for 180-degree frame flips in URDF between shoulder/elbow and elbow/wrist_tilt
        theta_tilt = q[1] - q[2] + q[3]  # shoulder - elbow + wrist_tilt
        theta_roll = q[0] + q[4]          # base + wrist_roll
        o = np.array([theta_tilt, theta_roll])

        # Orientation Jacobian: d(tilt,roll)/dq (gripper excluded — it's joint-space, not task-space)
        Jw = np.array([
            [0, 1, -1, 1, 0, 0],
            [1, 0, 0, 0, 1, 0],
        ])

        state = ManipulatorState(
            p=ptip,
            o=o,
            gripper_open=(gripper_state >= GRIPPER_MOTOR_OPEN_RAD),  # Assuming open if above a certain threshold
            q=q
        )

        return state, Jv, Jw

    def get_tip_transform(self, q: np.ndarray) -> np.ndarray:
        """
        Compute the 4x4 homogeneous transform of the tip frame in world coordinates.

        Args:
            q: Joint angles (6D, with gripper in motor radians)

        Returns:
            4x4 numpy array — tip-to-world homogeneous transform
        """
        q_fk = q.copy()
        q_fk[GRIPPER_JOINT_INDEX] = gripper_rad_to_meters(q[GRIPPER_JOINT_INDEX])
        ptip, Rtip, _, _ = super().fkin(q_fk)
        return T_from_Rp(Rtip, ptip)

    def _fkin_packager(self, q):
        state, Jv, Jw = self.fkin(q)
        x = state.get_task()                        # 5D: [x, y, z, tilt, roll]
        J = np.vstack((Jv[:, :5], Jw[:, :5]))      # 5x5: exclude gripper column
        return x, J

    def ikin(self, desired_state: ManipulatorState) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the inverse kinematics for the given desired end effector pose.

        The gripper DOF (q[5]) is set directly from desired_state.gripper_open
        and held fixed while NR-IK solves for the 5 rotational/positional joints.

        Parameters:
        desired_state (ManipulatorState): The desired state of the end effector in the base frame.

        Returns:
        - q (6D joint angles including gripper)
        - qd (6D zero velocities)
        """
        x = desired_state.get_task()  # 5D: [x, y, z, tilt, roll]
        gripper_q = GRIPPER_MOTOR_OPEN_RAD if desired_state.gripper_open else GRIPPER_MOTOR_CLOSED_RAD

        q = Q_READY.copy()
        q[GRIPPER_JOINT_INDEX] = gripper_q

        p, J = self._fkin_packager(q)  # p is 5D, J is 5x5
        e = x - p

        for _ in range(IK_MAX_ITERATIONS):
            if np.linalg.norm(e) <= IK_TOLERANCE:
                break
            qd_5 = _damped_pinv(J) @ e
            q[:5] += qd_5 * IK_SIM_DT  # Only update joints 0-4; gripper stays fixed
            p, J = self._fkin_packager(q)
            e = x - p
        
        # self.node.get_logger().info(f"IK solved in {_} iterations with final error {np.linalg.norm(e):.4f}. J:\n{J}")

        return q, np.zeros_like(q)
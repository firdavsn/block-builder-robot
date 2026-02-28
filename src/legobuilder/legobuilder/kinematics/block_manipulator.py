"""
This module handles the manipulation of blocks in the lego builder system using the 
kinematics of the robotic arm. 

It handles the block based kinematics with the gripper.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from math import pi

from legobuilder.kinematics.kinematic_chain import KinematicChain, JointType, _damped_pinv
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

        tilt = np.array([self.o[0]])  # Ensure tilt is a 1D array for concatenation
        return np.concatenate((self.p, tilt))  # [x, y, z, tilt]
    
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

class BlockManipulator:
    """
    This class handles the manipulation of blocks in the
    block assembler system using the kinematics of the robotic arm.
    """

    def __init__(self, tip_chain: KinematicChain, camera_chain: KinematicChain = None):
        """
        Initializes the BlockManipulator with pre-built kinematic chains.

        Parameters:
        tip_chain: KinematicChain from world to tip (6 DOFs)
        camera_chain: KinematicChain from world to camera_link (4 DOFs), optional
        """
        self._tip_chain = tip_chain
        self._camera_chain = camera_chain
        self.node = tip_chain.node
        self.tilt_joint_indices = TILT_JOINT_INDICES
        self.roll_joint_indices = ROLL_JOINT_INDICES
        self.logger = tip_chain.node.get_logger()

        # Build camera DOF → full q index mapping
        if camera_chain is not None:
            tip_names = [s.name for s in tip_chain.chain if s.type != JointType.FIXED]
            cam_names = [s.name for s in camera_chain.chain if s.type != JointType.FIXED]
            self._camera_dof_map = [tip_names.index(n) for n in cam_names]


    def fkin_all(self, q: np.ndarray, recompute=False) -> dict[str, np.ndarray]:
        """
        Returns intermediate joint positions as a dict.

        By default, returns cached positions from the last fkin() call.
        Set recompute=True to recompute from scratch.

        Args:
            q: Joint angles (ignored if recompute=False)
            recompute: If True, recompute FK before returning positions
        """
        if recompute:
            q_fk = q.copy()
            q_fk[GRIPPER_JOINT_INDEX] = gripper_rad_to_meters(q[GRIPPER_JOINT_INDEX])
            self._tip_chain.fkin(q_fk)
        return self._tip_chain.joint_positions

    def fkin(self, q: np.ndarray, recompute=True) -> tuple[ManipulatorState, np.ndarray, np.ndarray]:
        """
        Computes the forward kinematics for the given joint values.

        Results are cached in self.state, self.Jv, self.Jw (and chain-level caches).
        Set recompute=False to return cached results from the last call.

        Parameters:
        q: Joint values for the robotic arm, including the gripper (ignored if recompute=False)
        recompute: If True (default), recompute FK. If False, return cached results.

        Returns:
        The state of the manipulator, including the position and orientation of the tip, and the gripper state.
        """
        if not recompute:
            return self.state, self.Jv, self.Jw

        gripper_state = q[GRIPPER_JOINT_INDEX]

        # Convert gripper motor radians to URDF prismatic meters for FK
        q_fk = q.copy()
        q_fk[GRIPPER_JOINT_INDEX] = gripper_rad_to_meters(gripper_state)
        ptip, _, Jv, _ = self._tip_chain.fkin(q_fk)

        # Extract theta_tilt and theta_roll from the joint states
        # Signs account for 180-degree frame flips in URDF between shoulder/elbow and elbow/wrist_tilt
        theta_tilt = q[1] - q[2] + q[3]  # shoulder - elbow + wrist_tilt
        theta_roll = q[0] + q[4]          # base + wrist_roll
        o = np.array([theta_tilt, theta_roll])

        # Orientation Jacobian: d(tilt)/dq
        Jw = np.array([
            [0, 1, -1, 1, 0, 0],
        ])

        state = ManipulatorState(
            p=ptip,
            o=o,
            gripper_open=(gripper_state >= GRIPPER_MOTOR_OPEN_RAD),
            q=q
        )

        # Cache results
        self.state = state
        self.Jv = Jv
        self.Jw = Jw

        self.logger

        return state, Jv, Jw

    def get_tip_transform(self, q: np.ndarray, recompute=False) -> np.ndarray:
        """
        Compute the 4x4 homogeneous transform of the tip frame in world coordinates.

        By default, returns cached results from the last fkin() call.
        Set recompute=True to recompute from scratch.

        Args:
            q: Joint angles (6D, with gripper in motor radians). Ignored if recompute=False.
            recompute: If True, recompute FK before returning transform.
        """
        if recompute:
            q_fk = q.copy()
            q_fk[GRIPPER_JOINT_INDEX] = gripper_rad_to_meters(q[GRIPPER_JOINT_INDEX])
            self._tip_chain.fkin(q_fk)
        return T_from_Rp(self._tip_chain.tip_rot, self._tip_chain.tip_pos)

    def get_camera_transform(self, q: np.ndarray, recompute=False) -> np.ndarray:
        """
        Compute the 4x4 homogeneous transform of camera_link in world coordinates.

        By default, returns cached results from the last fkin() call on the camera chain.
        Set recompute=True to recompute from scratch.

        Args:
            q: Joint angles (6D, with gripper in motor radians). Ignored if recompute=False.
            recompute: If True, recompute FK before returning transform.
        """
        if recompute:
            q_cam = np.array([q[i] for i in self._camera_dof_map])
            self._camera_chain.fkin(q_cam)
        return T_from_Rp(self._camera_chain.tip_rot, self._camera_chain.tip_pos)

    def _fkin_packager(self, q):
        state, Jv, Jw = self.fkin(q)
        x = state.get_task()                        # 5D: [x, y, z, tilt]
        J = np.vstack((Jv[:, :4], Jw[:, :4]))      # 4x4: exclude gripper columns
        return x, J

    def ikin(self, desired_state: ManipulatorState, q_seed=None, visualize_elbow_down=False) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the inverse kinematics for the given desired end effector pose.

        The gripper DOF (q[5]) is set directly from desired_state.gripper_open
        and held fixed while NR-IK solves for the 5 rotational/positional joints.

        Parameters:
        desired_state (ManipulatorState): The desired state of the end effector in the base frame.
        q_seed: Optional initial joint configuration to seed NR from (6D). If None, uses Q_READY.
        visualize_elbow_down: If True and the solution has q[2] <= 0, animate the NR iteration.

        Returns:
        - q (6D joint angles including gripper)
        - qd (6D zero velocities)
        """
        x = desired_state.get_task()  # 5D: [x, y, z, tilt]
        gripper_q = GRIPPER_MOTOR_OPEN_RAD if desired_state.gripper_open else GRIPPER_MOTOR_CLOSED_RAD

        q = q_seed.copy() if q_seed is not None else Q_READY.copy()
        q[GRIPPER_JOINT_INDEX] = gripper_q

        p, J = self._fkin_packager(q)  # p is 5D, J is 5x5
        e = x - p

        history = [] if visualize_elbow_down else None

        iterations = 0
        for iterations in range(IK_MAX_ITERATIONS):
            if np.linalg.norm(e) <= IK_TOLERANCE:
                break
            if history is not None:
                history.append({k: v.copy() for k, v in self._tip_chain.joint_positions.items()})
            qd_4 = _damped_pinv(J) @ e
            q[:4] += qd_4 * IK_SIM_DT  # Only update joints 0-3; gripper stays fixed
            p, J = self._fkin_packager(q)
            e = x - p

        final_err = np.linalg.norm(e)
        if final_err > IK_TOLERANCE:
            roll_err = e[4] if len(e) > 4 else 0.0
            self.node.get_logger().warning(
                f"IK did NOT converge in {iterations} iters: "
                f"err={final_err:.4f}"
            )
            return None, None
        else:
            self.node.get_logger().info(
                f"IK converged in {iterations} iters: "
                f"final_err={final_err:.4f}"
            )


        if visualize_elbow_down and q[2] <= 0:
            # Append final frame
            history.append({k: v.copy() for k, v in self._tip_chain.joint_positions.items()})
            self._animate_ik(history, desired_state)

        q[4] = desired_state.o[1] + q[0]  # Enforce roll = base + wrist_roll
        # Wrap to keep within [-pi/2, pi/2]
        if q[4] > pi/2:
            q[4] -= pi
        elif q[4] < -pi/2:
            q[4] += pi

        return q, np.zeros_like(q)

    def _animate_ik(self, history, desired_state=None):
        """Animate the NR-IK solve as a 3D arm moving through iterations."""
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        from matplotlib.animation import FuncAnimation

        # Subsample to ~200 frames max for smooth playback
        n = len(history)
        max_frames = 200
        if n > max_frames:
            indices = np.linspace(0, n - 1, max_frames, dtype=int)
            history = [history[i] for i in indices]

        joint_names = list(history[0].keys())

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        # Static: desired target
        if desired_state is not None and desired_state.p is not None:
            ax.scatter(*desired_state.p, color='red', marker='x', s=100, label='Target')

        line, = ax.plot([], [], [], 'o-', color='steelblue', linewidth=2, markersize=5)
        tip_marker, = ax.plot([], [], [], 'o', color='green', markersize=8)
        title = ax.set_title('')

        # Compute axis limits from all frames
        all_pts = np.array([[pos for pos in frame.values()] for frame in history])
        all_pts = all_pts.reshape(-1, 3)
        if desired_state is not None and desired_state.p is not None:
            all_pts = np.vstack([all_pts, desired_state.p])
        margin = 0.05
        for setter, idx in [(ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)]:
            lo, hi = all_pts[:, idx].min() - margin, all_pts[:, idx].max() + margin
            setter(lo, hi)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_aspect('equal')

        origin = np.zeros(3)

        def update(frame_idx):
            positions = history[frame_idx]
            pts = np.array([origin] + [positions[name] for name in joint_names])
            line.set_data(pts[:, 0], pts[:, 1])
            line.set_3d_properties(pts[:, 2])
            tip = pts[-1]
            tip_marker.set_data([tip[0]], [tip[1]])
            tip_marker.set_3d_properties([tip[2]])
            title.set_text(f'IK Iteration {frame_idx + 1}/{len(history)}')
            return line, tip_marker, title

        anim = FuncAnimation(fig, update, frames=len(history), interval=30, blit=False)
        ax.legend()
        plt.show()
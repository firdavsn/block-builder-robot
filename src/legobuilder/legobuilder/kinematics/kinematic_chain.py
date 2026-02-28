"""Kinematic chain utilities for forward kinematics, Jacobian, and inverse kinematics."""

import enum
import rclpy
import numpy as np

from dataclasses import dataclass, field
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String
from urdf_parser_py.urdf import Robot

from legobuilder.kinematics.transform_utils import *
from legobuilder.kinematics.trajectory_utils import goto5
from legobuilder.config import Q_READY, IK_MAX_ITERATIONS, IK_TOLERANCE, IK_SIM_DT


def _info(node, string):
    node.get_logger().info("KinematicChain: " + string)


def _error(node, string):
    node.get_logger().error("KinematicChain: " + string)
    raise Exception(string)


def _read_urdf(node):
    """Read URDF from /robot_description topic."""
    _info(node, "Waiting for the URDF to be published...")

    html = None

    def callback(msg):
        nonlocal html
        html = msg.data

    topic = '/robot_description'
    quality = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
    sub = node.create_subscription(String, topic, callback, quality)

    while html is None:
        rclpy.spin_once(node)

    node.destroy_subscription(sub)
    return html


def _parse_urdf(node, html, baseframe, tipframe):
    """Parse URDF to find kinematic chain from baseframe to tipframe."""
    robot = Robot.from_xml_string(html)
    _info(node, "Processing URDF for robot '%s'" % robot.name)
    _info(node, "Building chain from '%s' to '%s'" % (baseframe, tipframe))

    chain = []

    # Walk backwards from tip to base (each child has one parent)
    frame = tipframe
    while frame != baseframe:
        joints = [j for j in robot.joints if j.child == frame]
        if len(joints) == 0:
            _error(node, "Unable find joint connecting to '%s'" % frame)
        elif len(joints) != 1:
            _error(node, "Unable find unique joint connecting to '%s'" % frame)
        joint = joints[0]

        if joint.parent == frame:
            _error(node, "Joint '%s' connects '%s' to itself" % (joint.name, frame))
        frame = joint.parent

        # Determine joint type
        if joint.type == 'revolute' or joint.type == 'continuous':
            type = JointType.REVOLUTE
        elif joint.type == 'prismatic':
            type = JointType.LINEAR
        elif joint.type == 'fixed':
            type = JointType.FIXED
        else:
            _error(node, "Joint '%s' has unknown type '%s'" % (joint.name, joint.type))

        # Get axis (if applicable)
        if type is JointType.FIXED:
            nlocal = None
        else:
            nlocal = n_from_URDF_axis(joint.axis)
            mag = np.sqrt(np.inner(nlocal, nlocal))
            if abs(mag - 1) > 1e-6:
                _info(node, "WARNING Joint '%s' axis needed normalization" % joint.name)
            nlocal = nlocal / mag

        # Get transform
        if joint.origin is None:
            _info(node, "WARNING Joint '%s' has no <origin>" % joint.name)
            Tshift = Teye()
        else:
            Tshift = T_from_URDF_origin(joint.origin)

        chain.insert(0, URDFStep(name=joint.name, type=type, Tshift=Tshift, nlocal=nlocal))

    return chain

def _damped_pinv(J: np.ndarray, gamma: float = 0.001) -> np.ndarray:
    """Damped pseudo-inverse via SVD."""
    U, S, Vt = np.linalg.svd(J)
    S_plus = np.zeros((len(Vt), len(U.T)))
    for i in range(len(S)):
        if gamma <= 0.0:
            S_plus[i][i] = 1 / S[i] if S[i] != 0.0 else 0.0
        else:
            if S[i] < gamma:
                S_plus[i][i] = S[i] / (gamma**2)
            else:
                S_plus[i][i] = 1 / S[i]
    return Vt.T @ S_plus @ U.T


class IKinConfig:
    """Base class for inverse kinematics configuration."""
    pass


@dataclass
class NRIKinConfig(IKinConfig):
    """Newton-Raphson iterative IK configuration."""
    x_desired: np.ndarray
    q_guess: np.ndarray = field(default_factory=lambda: Q_READY.copy())
    max_iter: int = IK_MAX_ITERATIONS
    tolerance: float = IK_TOLERANCE
    sim_dt: float = IK_SIM_DT
    gamma: float = 0.001
    fkin_packager: callable = None # Function that takes q and returns (x, J) for IK error and Jacobian


@dataclass
class VInvIKinConfig(IKinConfig):
    """Velocity inverse kinematics configuration (real-time, per-timestep)."""
    p_init: np.ndarray      # Interpolation start position
    p_final: np.ndarray     # Interpolation end position
    t: float                # Time elapsed in active movement phase
    duration: float         # Total movement duration
    q_curr: np.ndarray      # Current joint angles
    dt: float               # Control timestep
    lambda_: float          # Position error feedback gain
    pos_error: np.ndarray   # Accumulated position error (modified in-place)
    gamma: float = 0.001


class JointType(enum.Enum):
    FIXED = 0
    REVOLUTE = 1
    LINEAR = 2


class URDFStep:
    """Single step in kinematic chain (fixed, revolute, or linear joint)."""

    def __init__(self, name, type, Tshift, nlocal):
        self.name = name        # Joint name
        self.type = type        # JointType enum
        self.Tshift = Tshift    # Transform w.r.t. previous frame
        self.nlocal = nlocal    # Joint axis in local frame
        self.dof = None         # DOF index (None if FIXED)


class KinematicChain:
    """Kinematic chain from URDF for forward kinematics and Jacobian computation."""

    def __init__(self, node, baseframe, tipframe, expectedjointnames):
        """
        Initialize chain from URDF.

        Args:
            node: ROS node for communication
            baseframe: Base frame name
            tipframe: Tip frame name
            expectedjointnames: List of expected active joint names
        """
        self.node = node

        html = _read_urdf(node)
        self.chain = _parse_urdf(node, html, baseframe, tipframe)
        self.steps = len(self.chain)

        # Assign DOF indices
        dof = 0
        for step in self.chain:
            if step.type == JointType.FIXED:
                step.dof = None
            else:
                step.dof = dof
                dof += 1
        self.dofs = dof

        _info(node, "URDF has %d steps, %d active DOFs:" % (self.steps, self.dofs))
        for (i, step) in enumerate(self.chain):
            dof_str = "      " if step.dof is None else "DOF #%d" % step.dof
            _info(node, "Step #%d %-8s %s '%s'" % (i, step.type.name, dof_str, step.name))

        # Verify joint names match
        jointnames = [s.name for s in self.chain if s.type != JointType.FIXED]
        if jointnames != list(expectedjointnames):
            _error(node, "Chain does not match expected names: " + str(expectedjointnames))

    def fkin(self, q):
        """
        Compute forward kinematics.

        Caches intermediate results in self.joint_positions, self.joint_transforms,
        self.tip_pos, and self.tip_rot for reuse by fkin_all() and other accessors.

        Args:
            q: Joint angles/positions array

        Returns:
            (ptip, Rtip, Jv, Jw): Tip position, rotation, linear and angular Jacobians
        """
        if len(q) != self.dofs:
            _error(self.node, "Given %d joint angles, expected %d" % (len(q), self.dofs))

        type_list = []
        p_list = []
        n_list = []

        joint_positions = {}
        joint_transforms = {}

        T = Teye()

        # Walk up the chain
        for step in self.chain:
            if step.type is JointType.REVOLUTE:
                T = T @ step.Tshift @ T_from_Rp(Rotn(step.nlocal, q[step.dof]), pzero())
            elif step.type is JointType.LINEAR:
                T = T @ step.Tshift @ T_from_Rp(Reye(), step.nlocal * q[step.dof])
            else:
                T = T @ step.Tshift

            if step.type != JointType.FIXED:
                type_list.append(step.type)
                p_list.append(p_from_T(T))
                n_list.append(R_from_T(T) @ step.nlocal)
                joint_positions[step.name] = p_from_T(T)
                joint_transforms[step.name] = T.copy()

        ptip = p_from_T(T)
        Rtip = R_from_T(T)

        # Cache results
        self.joint_positions = joint_positions
        self.joint_transforms = joint_transforms
        self.tip_pos = ptip
        self.tip_rot = Rtip

        # Build Jacobians
        Jv = np.zeros((3, self.dofs))
        Jw = np.zeros((3, self.dofs))
        for i in range(self.dofs):
            if type_list[i] is JointType.REVOLUTE:
                Jv[:, i] = cross(n_list[i], (ptip - p_list[i]))
                Jw[:, i] = n_list[i]
            elif type_list[i] is JointType.LINEAR:
                Jv[:, i] = n_list[i]
                Jw[:, i] = pzero()

        return (ptip, Rtip, Jv, Jw)

    def fkin_all(self, q, recompute=False):
        """
        Returns intermediate joint positions as a dict.

        By default, returns cached joint_positions from the last fkin() call.
        Set recompute=True to recompute from scratch (calls fkin(q) internally).

        Args:
            q: Joint angles/positions array (ignored if recompute=False)
            recompute: If True, recompute FK before returning positions

        Returns:
            dict mapping joint name -> 3D world position (for each active DOF)
        """
        if recompute:
            self.fkin(q)
        return self.joint_positions

    def ikin(self, config: IKinConfig) -> tuple[np.ndarray, np.ndarray]:
        """Inverse kinematics dispatcher. Returns (q, qd)."""
        if isinstance(config, NRIKinConfig):
            if not config.fkin_packager:
                config.fkin_packager = lambda q: (self.fkin(q)[0], self.fkin(q)[2]) # Default to using position and linear Jacobian
            return self._nr_ikin(config)
        elif isinstance(config, VInvIKinConfig):
            return self._velocity_ikin(config)
        raise ValueError(f"Unknown IKinConfig type: {type(config)}")

    def _nr_ikin(self, config: NRIKinConfig) -> tuple[np.ndarray, np.ndarray]:
        """Newton-Raphson iterative IK solver."""
        q = config.q_guess.copy()
        p, J = config.fkin_packager(q)
        e = config.x_desired - p
        iter_ = 0
        while np.linalg.norm(e) > config.tolerance:
            if iter_ > config.max_iter:
                _info(self.node, "IK did not converge")
                return q, np.zeros_like(q)
            qd = _damped_pinv(J, config.gamma) @ e
            q = q + qd * config.sim_dt
            p, J = config.fkin_packager(q)
            e = config.x_desired - p
            iter_ += 1
        return q, np.zeros_like(q)

    def _velocity_ikin(self, config: VInvIKinConfig) -> tuple[np.ndarray, np.ndarray]:
        """Velocity-based IK for real-time trajectory tracking."""
        (_, _, Jv, _) = self.fkin(config.q_curr)
        p, v, _ = goto5(config.t, config.duration, config.p_init, config.p_final)
        Jpinv = _damped_pinv(Jv, config.gamma)
        qd = Jpinv @ (v + config.lambda_ * config.pos_error)
        q = config.q_curr + qd * config.dt
        config.pos_error[:] = p - self.fkin(q)[0]
        return q, qd


class MultipleKinematicChains:
    """Compose multiple kinematic chains for complex robots."""

    def __init__(self, elements, directions, jointnames):
        """
        Args:
            elements: List of KinematicChain objects
            directions: List of 1 (forward) or -1 (backward) for each chain
            jointnames: Full list of joint names for the robot
        """
        self.chains = elements
        self.directions = directions
        self.jointnames = jointnames
        self.n_joints = len(jointnames)

        # Pre-compute index mapping
        self.index_maps = []
        for chain in self.chains:
            chain_indices = []
            for step in chain.chain:
                if step.type != 'FIXED' and step.dof is not None:
                    try:
                        idx = self.jointnames.index(step.name)
                        chain_indices.append(idx)
                    except ValueError:
                        print(f"Error: Joint '{step.name}' not found in jointnames list.")
            self.index_maps.append(chain_indices)

    def fkin(self, q):
        """
        Compute forward kinematics for composed chain.

        Returns:
            (p, R, Jv, Jw): Position, rotation, linear and angular Jacobians
        """
        p_curr = pzero()
        R_curr = Reye()
        Jv_curr = np.zeros((3, self.n_joints))
        Jw_curr = np.zeros((3, self.n_joints))

        for chain, direction, indices in zip(self.chains, self.directions, self.index_maps):
            q_sub = np.array([q[k] for k in indices])
            (p_seg, R_seg, Jv_seg_local, Jw_seg_local) = chain.fkin(q_sub)

            # Expand Jacobians to full size
            Jv_seg = np.zeros((3, self.n_joints))
            Jw_seg = np.zeros((3, self.n_joints))
            if len(indices) > 0:
                Jv_seg[:, indices] = Jv_seg_local
                Jw_seg[:, indices] = Jw_seg_local

            # Handle reverse direction
            if direction == -1:
                p_seg_inv = -R_seg.T @ p_seg
                R_seg_inv = R_seg.T
                Jw_seg_inv = -R_seg.T @ Jw_seg
                cross_term = np.cross(p_seg, Jw_seg, axis=0)
                Jv_seg_inv = -R_seg.T @ (Jv_seg + cross_term)

                p_seg = p_seg_inv
                R_seg = R_seg_inv
                Jv_seg = Jv_seg_inv
                Jw_seg = Jw_seg_inv

            # Compose with previous
            p_next = p_curr + R_curr @ p_seg
            R_next = R_curr @ R_seg
            Jw_next = Jw_curr + R_curr @ Jw_seg
            p_rel = R_curr @ p_seg
            cross_term = np.cross(p_rel, Jw_curr, axis=0)
            Jv_next = Jv_curr + (R_curr @ Jv_seg) - cross_term

            p_curr = p_next
            R_curr = R_next
            Jv_curr = Jv_next
            Jw_curr = Jw_next

        return (p_curr, R_curr, Jv_curr, Jw_curr)

"""
Pure-function ROS message serialization helpers for the Brain node.

Every function here takes plain data in and returns a ROS message object.
No ROS node reference, no publishers, no mutable state.
"""

import numpy as np

from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import Header

from legobuilder_interfaces.msg import (
    IKRequestMsg,
    TrajectoryStateMsg,
    TrajectoryCommandMsg,
    GripCheckRequestMsg,
    ScanRequestMsg,
)

from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.config import NUM_DOFS, JOINT_NAMES


# ---------------------------------------------------------------------------
# IK request / response helpers
# ---------------------------------------------------------------------------

def build_ik_request(
    trajectory_states: list[TrajectoryState],
    request_type: int,
    request_id: str,
    stamp,
) -> IKRequestMsg:
    """Build an IKRequestMsg from trajectory states.

    Args:
        trajectory_states: List of TrajectoryState objects describing the
            desired waypoints.
        request_type: One of IKRequestMsg.REQUEST_PRIMARY, etc.
        request_id: Unique string identifier for this request.
        stamp: A ROS ``builtin_interfaces/Time`` message (e.g. from
            ``clock.now().to_msg()``).

    Returns:
        A fully populated IKRequestMsg ready to publish.
    """
    msg = IKRequestMsg()
    msg.header.stamp = stamp
    msg.request_id = request_id
    msg.request_type = request_type

    positions = []
    tilts = []
    rolls = []
    gripper_open = []
    q_preset = []
    qd_preset = []
    needs_ik = []
    min_durations = []
    delay_befores = []
    delay_afters = []

    for state in trajectory_states:
        ms = state.final_state
        if ms.q is not None:
            # Already has joint solution -- pass through
            needs_ik.append(False)
            q_preset.extend(ms.q.tolist())
            qd_preset.extend(
                ms.qd.tolist() if ms.qd is not None else [0.0] * NUM_DOFS
            )
            # Fill placeholders for Cartesian fields
            positions.extend([0.0, 0.0, 0.0])
            tilts.append(0.0)
            rolls.append(0.0)
            gripper_open.append(ms.gripper_open)
        else:
            # Needs IK
            needs_ik.append(True)
            positions.extend(ms.p.tolist())
            tilts.append(float(ms.o[0]))
            rolls.append(float(ms.o[1]))
            gripper_open.append(ms.gripper_open)
            # Fill placeholders for preset fields
            q_preset.extend([0.0] * NUM_DOFS)
            qd_preset.extend([0.0] * NUM_DOFS)

        min_durations.append(
            float(state.min_duration) if state.min_duration is not None else 0.0
        )
        delay_befores.append(
            float(state.delay_before) if state.delay_before is not None else 0.0
        )
        delay_afters.append(
            float(state.delay_after) if state.delay_after is not None else 0.0
        )

    msg.positions = positions
    msg.tilts = tilts
    msg.rolls = rolls
    msg.gripper_open = gripper_open
    msg.q_preset = q_preset
    msg.qd_preset = qd_preset
    msg.needs_ik = needs_ik
    msg.min_durations = min_durations
    msg.delay_befores = delay_befores
    msg.delay_afters = delay_afters

    return msg


def apply_ik_solutions(
    trajectory_states: list[TrajectoryState],
    q_solutions: list[float],
    num_dofs: int = NUM_DOFS,
) -> None:
    """Fill solved joint angles from an IK response into trajectory states.

    Mutates *trajectory_states* in place (same semantics as
    ``BrainNode._apply_ik_solutions``).

    Args:
        trajectory_states: The states whose ``final_state.q`` / ``final_state.qd``
            will be filled.
        q_solutions: Flat list of joint angles returned by the IK solver
            (length = ``len(trajectory_states) * num_dofs``).
        num_dofs: Number of degrees of freedom per state.
    """
    for i, state in enumerate(trajectory_states):
        q = np.array(q_solutions[i * num_dofs:(i + 1) * num_dofs])
        state.final_state.q = q
        if state.final_state.qd is None:
            state.final_state.qd = np.zeros(num_dofs)


# ---------------------------------------------------------------------------
# Trajectory command
# ---------------------------------------------------------------------------

def build_trajectory_command(
    states: list[TrajectoryState],
    command: int,
    stamp,
) -> TrajectoryCommandMsg:
    """Build a TrajectoryCommandMsg from a list of TrajectoryState objects.

    Args:
        states: Waypoints to pack into the message.
        command: One of ``TrajectoryCommandMsg.COMMAND_APPEND_FRONT``,
            ``COMMAND_APPEND_BACK``, or ``COMMAND_REPLACE``.
        stamp: A ROS ``builtin_interfaces/Time`` message.

    Returns:
        A fully populated TrajectoryCommandMsg ready to publish.
    """
    msg = TrajectoryCommandMsg()
    msg.header = Header()
    msg.header.stamp = stamp
    msg.header.frame_id = 'world'
    msg.command = command

    for state in states:
        state_msg = TrajectoryStateMsg()

        # Joint space (ensure float values for ROS message)
        state_msg.q = (
            [float(x) for x in state.final_state.q]
            if state.final_state.q is not None
            else [0.0] * len(JOINT_NAMES)
        )
        state_msg.qd = (
            [float(x) for x in state.final_state.qd]
            if state.final_state.qd is not None
            else [0.0] * len(JOINT_NAMES)
        )

        # Cartesian space
        if state.final_state.p is not None:
            state_msg.p = Point(
                x=float(state.final_state.p[0]),
                y=float(state.final_state.p[1]),
                z=float(state.final_state.p[2]),
            )
        else:
            state_msg.p = Point()

        if state.final_state.v is not None:
            state_msg.pd = Vector3(
                x=float(state.final_state.v[0]),
                y=float(state.final_state.v[1]),
                z=float(state.final_state.v[2]),
            )
        else:
            state_msg.pd = Vector3()

        # Timing (ensure float values for ROS message)
        state_msg.min_duration = (
            float(state.min_duration) if state.min_duration is not None else 0.0
        )
        state_msg.delay_before = (
            float(state.delay_before) if state.delay_before is not None else 0.0
        )
        state_msg.delay_after = (
            float(state.delay_after) if state.delay_after is not None else 0.0
        )

        msg.states.append(state_msg)

    return msg


# ---------------------------------------------------------------------------
# Grip check
# ---------------------------------------------------------------------------

def build_grip_check_request(
    request_id: str,
    stamp,
) -> GripCheckRequestMsg:
    """Build a GripCheckRequestMsg.

    Args:
        request_id: Unique identifier for this grip check.
        stamp: A ROS ``builtin_interfaces/Time`` message.

    Returns:
        A populated GripCheckRequestMsg ready to publish.
    """
    msg = GripCheckRequestMsg()
    msg.header.stamp = stamp
    msg.request_id = request_id
    return msg


# ---------------------------------------------------------------------------
# Scan request
# ---------------------------------------------------------------------------

def build_scan_request(
    request_id: str,
    camera_to_world: np.ndarray,
    stamp=None,
) -> ScanRequestMsg:
    """Build a ScanRequestMsg with a flattened 4x4 camera-to-world matrix.

    Args:
        request_id: Unique identifier for this scan.
        camera_to_world: A 4x4 numpy array representing the camera-to-world
            transform.
        stamp: An optional ROS ``builtin_interfaces/Time`` message.  If
            ``None`` the header stamp is left at its default (zero).

    Returns:
        A populated ScanRequestMsg ready to publish.
    """
    msg = ScanRequestMsg()
    msg.request_id = request_id
    msg.camera_to_world = camera_to_world.flatten().tolist()
    if stamp is not None:
        msg.header.stamp = stamp
    return msg

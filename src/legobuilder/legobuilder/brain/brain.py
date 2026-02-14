"""
Brain node for legobuilder.
Central coordinator between perception (Detector) and action (Manipulator).
Focused on ROS management: subscriptions, publishers, heartbeats.
"""
    
from collections import defaultdict
import rclpy
import numpy as np
from rclpy.node import Node

from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import Header, Bool

from legobuilder_interfaces.msg import (
    ContourInfoArray,
    TrajectoryStateMsg,
    TrajectoryCommandMsg,
    TrajectoryCompleteMsg,
    ContactMsg,
)

from legobuilder.kinematics.trajectory import TrajectoryState, P_OR_Q
from legobuilder.kinematics.kinematic_chain import KinematicChain

from legobuilder.config import (
    Q_READY,
    JOINT_NAMES,
    DURATION,
    COLLISION_WAIT_DURATION,
    HEARTBEAT_RATE,
    HEARTBEAT_TIMEOUT,
)
from legobuilder.brain.process import BrainProcessor
from legobuilder.schemas import ObjectType, Object


class BrainNode(Node):
    """
    Brain node that coordinates perception and action.
    Handles ROS communication; delegates processing to BrainProcessor.
    """

    def __init__(self, name):
        super().__init__(name)

        self.logger = self.get_logger()
        self.clock = self.get_clock()
        self.start_time = self.clock.now()

        # Initialize kinematic chain for IK computation
        self.chain = KinematicChain(self, "world", "tip", JOINT_NAMES)

        # Initialize processor (handles all processing logic)
        self.processor = BrainProcessor(
            logger=self.logger,
            get_t_func=self.get_t,
            chain=self.chain,
        )

        # State tracking
        self.executing_trajectory = False

        # Node online status tracking
        self.is_manipulator_online = False
        self.is_detector_online = False
        self.manipulator_last_seen = None
        self.detector_last_seen = None

        # Heartbeat publisher
        self.pub_heartbeat = self.create_publisher(Bool, name + '/heartbeat', 10)

        # Heartbeat subscribers
        self.create_subscription(Bool, 'manipulator/heartbeat', self.recv_manipulator_heartbeat, 10)
        self.create_subscription(Bool, 'detector/heartbeat', self.recv_detector_heartbeat, 10)

        # Heartbeat timer
        self.create_timer(1.0 / HEARTBEAT_RATE, self.heartbeat_tick)

        # Publishers
        self.pub_trajectory_command = self.create_publisher(
            TrajectoryCommandMsg,
            name + '/trajectory_command',
            10
        )

        # Subscribers
        self.create_subscription(
            ContourInfoArray,
            'detector/contour_info',
            self.recv_contours,
            10
        )

        self.create_subscription(
            TrajectoryCompleteMsg,
            'manipulator/trajectory_complete',
            self.recv_trajectory_complete,
            10
        )

        self.create_subscription(
            ContactMsg,
            'manipulator/contact',
            self.recv_contact,
            10
        )

        self.logger.info("Brain node initialized and running...")

    def recv_manipulator_heartbeat(self, msg: Bool):
        """Callback for manipulator heartbeat."""
        was_online = self.is_manipulator_online
        self.is_manipulator_online = True
        self.manipulator_last_seen = self.get_t()
        if not was_online:
            self.logger.info("Manipulator is now online")

    def recv_detector_heartbeat(self, msg: Bool):
        """Callback for detector heartbeat."""
        was_online = self.is_detector_online
        self.is_detector_online = True
        self.detector_last_seen = self.get_t()
        if not was_online:
            self.logger.info("Detector is now online")

    def heartbeat_tick(self):
        """Publish heartbeat and check for timed-out nodes."""
        t = self.get_t()

        # Publish our heartbeat
        self.pub_heartbeat.publish(Bool(data=True))

        # Check for timed-out nodes
        if self.is_manipulator_online and self.manipulator_last_seen is not None:
            if t - self.manipulator_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Manipulator went offline")
                self.is_manipulator_online = False

        if self.is_detector_online and self.detector_last_seen is not None:
            if t - self.detector_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Detector went offline")
                self.is_detector_online = False

    def recv_trajectory_complete(self, msg: TrajectoryCompleteMsg):
        """Callback for receiving trajectory completion from manipulator."""
        self.logger.info(f"Trajectory completed. States executed: {msg.states_executed}")
        self.executing_trajectory = False

    def recv_contact(self, msg: ContactMsg):
        """Callback for receiving contact/collision from manipulator."""
        self.logger.info(f"Contact detected: type={msg.contact_type}")
        self.logger.info(f"Position error: {list(msg.position_error)}")
        self.logger.info(f"States remaining: {msg.states_remaining}")

        # Send recovery trajectory to ready position
        recovery_state = TrajectoryState(
            mode=P_OR_Q.Q,
            q=Q_READY.copy(),
            qd=np.zeros(len(JOINT_NAMES)),
            min_duration=DURATION,
            delay_before=COLLISION_WAIT_DURATION,
            delay_after=0.0,
        )
        self._publish_trajectory_command([recovery_state], TrajectoryCommandMsg.COMMAND_REPLACE)
        self.executing_trajectory = True

    def get_t(self):
        """Get current time in seconds since node start."""
        now = self.clock.now()
        return (now - self.start_time).nanoseconds * 1e-9

    def recv_contours(self, msg: ContourInfoArray):
        """
        Callback for receiving contour info from detector.
        Handles preconditions and delegates processing to _process_contours.
        """
        # Precondition checks (ROS state management)
        if self.executing_trajectory:
            return

        # if not self.is_manipulator_online:
        #     return

        # Process contours through the pipeline
        trajectory_states = self._process_contours(msg.contours)

        if trajectory_states is None:
            return

        # Publish trajectory command (REPLACE clears queue and adds new states)
        self._publish_trajectory_command(trajectory_states, TrajectoryCommandMsg.COMMAND_REPLACE)
        self.executing_trajectory = True

        self.logger.info(f"Published {len(trajectory_states)} trajectory states")

    def _process_contours(self, contour_msgs) -> list[TrajectoryState] | None:
        """
        Full processing pipeline from contour messages to trajectory states.

        Args:
            contour_msgs: List of ContourInfoMsg from detector

        Returns:
            List of TrajectoryState if successful, None otherwise
        """
        # Step 1: Convert messages to objects
        objects = self.processor.convert_contour_msgs_to_objects(contour_msgs)

        # Step 2: Process through detection pipeline (buffer, cluster, detect)
        detected_objects = self.processor.process_objects(objects)

        if not detected_objects:
            return None

        self.logger.info(f"Detected {len(detected_objects)} stable objects")
        
        # Print number of each type of block detected
        type_counts = defaultdict(int)
        for obj in detected_objects:
            type_counts[obj.obj_type] += 1
        for obj_type, count in type_counts.items():
            self.logger.info(f"  {obj_type.name}: {count}")

        # TODO REMOVE - FOR TESTING ONLY
        if not self.is_manipulator_online:
            return None

        # Step 3: Plan trajectory
        trajectory_states = self.processor.plan_trajectory(detected_objects)

        if not trajectory_states:
            return None

        # Step 4: Compute kinematics (IK/FK and velocity conversion)
        trajectory_states = self.processor.compute_kinematics(trajectory_states)

        return trajectory_states

    def _publish_trajectory_command(
        self,
        states: list[TrajectoryState],
        command: int = TrajectoryCommandMsg.COMMAND_REPLACE
    ):
        """
        Publish trajectory command to manipulator.

        Args:
            states: List of TrajectoryState to send
            command: One of COMMAND_APPEND_FRONT, COMMAND_APPEND_BACK, COMMAND_REPLACE
        """
        msg = TrajectoryCommandMsg()
        msg.header = Header()
        msg.header.stamp = self.clock.now().to_msg()
        msg.header.frame_id = 'world'
        msg.command = command

        for state in states:
            state_msg = TrajectoryStateMsg()
            state_msg.mode = TrajectoryStateMsg.MODE_Q if state.mode == P_OR_Q.Q else TrajectoryStateMsg.MODE_P

            # Joint space (ensure float values for ROS message)
            state_msg.q = [float(x) for x in state.q] if state.q is not None else [0.0] * len(JOINT_NAMES)
            state_msg.qd = [float(x) for x in state.qd] if state.qd is not None else [0.0] * len(JOINT_NAMES)

            # Cartesian space
            if state.p is not None:
                state_msg.p = Point(x=float(state.p[0]), y=float(state.p[1]), z=float(state.p[2]))
            else:
                state_msg.p = Point()

            if state.pd is not None:
                state_msg.pd = Vector3(x=float(state.pd[0]), y=float(state.pd[1]), z=float(state.pd[2]))
            else:
                state_msg.pd = Vector3()

            # Timing (ensure float values for ROS message)
            state_msg.min_duration = float(state.min_duration) if state.min_duration is not None else 0.0
            state_msg.delay_before = float(state.delay_before) if state.delay_before is not None else 0.0
            state_msg.delay_after = float(state.delay_after) if state.delay_after is not None else 0.0

            msg.states.append(state_msg)

        self.pub_trajectory_command.publish(msg)

    def shutdown(self):
        """Shutdown the node."""
        self.destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = BrainNode('brain')

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

import rclpy
import numpy as np
import tf2_ros
import sys
from copy import deepcopy

from math               import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped, Point, Pose
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header, Bool
from std_msgs.msg       import Float32MultiArray

from legobuilder.kinematics.trajectory_utils import goto5
from legobuilder.kinematics.trajectory import Trajectory, TrajectoryState
from legobuilder.kinematics.gravity import WeightModel
from legobuilder.config import (
    MANIPULATOR_RATE as RATE,
    Q_READY,
    NUM_DOFS,
    JOINT_NAMES,
    DURATION,
    OUTER_RADIUS,
    INNER_RADIUS,
    BASE_MOTOR_POS,
    COLLISION_DETECTION,
    POSITION_ERROR_THRESHOLD,
    COLLISION_WAIT_DURATION,
    VELOCITY_ERROR_THRESHOLD,
    EFFORT_ERROR_THRESHOLD,
    STARTUP_GRAV_DURATION,
    TEST_GRAVITY,
    TEST_GRIPPER,
    TEST_GRIPPER_EFFORT,
    ARC_HEIGHT,
    ARC_SPEED,
    HEARTBEAT_RATE,
    HEARTBEAT_TIMEOUT,
    DISK_DIMS,
    STRIP_DIMS,
    GRIPPER_MOTOR_CLOSED_RAD,
    GRIPPER_MOTOR_OPEN_RAD,
    GRIPPER_PRISMATIC_CLOSED_M,
    GRIPPER_PRISMATIC_OPEN_M,
    GRIPPER_JOINT_INDEX,
    gripper_rad_to_meters,
)

from legobuilder_interfaces.msg import (
    TrajectoryStateMsg,
    TrajectoryCommandMsg,
    TrajectoryCompleteMsg,
    ContactMsg,
    GripFailureMsg,
)

from legobuilder.kinematics.block_manipulator import ManipulatorState

class ManipulatorNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future
        self.start_time = self.get_clock().now()
        self.logger = self.get_logger()

        # Create a temporary subscriber to grab the initial position.
        self.q0 = self.grabfbk()
        self.logger.info("Initial positions: %r" % self.q0)

        ##############################################################
        # INITIALIZE YOUR DATA!

        # Actual states
        self.q = self.q0
        self.qd = np.zeros_like(self.q0)
        self.tau = np.zeros_like(self.q0)

        # Command states
        self.qc = None
        self.qdc = None
        self.tauc = None

        self.logger.info(f"self.q0: {self.q0}")

        self.trajectory = Trajectory(self, self.q0, dt=1/RATE, clock=self.get_clock(), start_time=self.start_time)
        self.trajectory.add_states([
            # Lift shoulder while keeping rest constant
            TrajectoryState(
                min_duration=4, 
                final_state=ManipulatorState(q=np.array([self.q0[0], 0, self.q0[2], self.q0[3], self.q0[4], GRIPPER_MOTOR_CLOSED_RAD])),
                delay_before=STARTUP_GRAV_DURATION
            ),
            TrajectoryState(min_duration=4, final_state=ManipulatorState(q=Q_READY.copy())),
        ])  
        
        self.weight_model = WeightModel()
        
        self.executing_trajectory = False
        self.was_executing = False  # Track state changes for completion detection
        self._last_update_t = None  # For loop gap detection

        ##############################################################
        self.pubcmd = self.create_publisher(JointState, '/joint_commands', 10)

        # Publisher for visualization-ready joint states (gripper converted to meters)
        self.pub_joint_states_viz = self.create_publisher(
            JointState, '/joint_states_viz', 10
        )

        # Publishers for trajectory feedback to brain
        self.pub_trajectory_complete = self.create_publisher(
            TrajectoryCompleteMsg, 'manipulator/trajectory_complete', 10
        )
        self.pub_contact = self.create_publisher(
            ContactMsg, 'manipulator/contact', 10
        )
        self.pub_grip_failure = self.create_publisher(
            GripFailureMsg, 'manipulator/grip_failure', 10
        )

        # Counter for states executed
        self.states_executed = 0

        # Heartbeat system
        self.is_brain_online = False
        self.is_detector_online = False
        self.brain_last_seen = None
        self.detector_last_seen = None

        self.pub_heartbeat = self.create_publisher(Bool, name + '/heartbeat', 10)
        self.create_subscription(Bool, 'brain/heartbeat', self.recv_brain_heartbeat, 10)
        self.create_subscription(Bool, 'detector/heartbeat', self.recv_detector_heartbeat, 10)
        self.create_timer(1.0 / HEARTBEAT_RATE, self.heartbeat_tick)

        # Create a subscriber to continually receive joint state messages.
        self.q = self.q0.copy()
        self.create_subscription(JointState, '/joint_states', self.recvact, 10)

        # Subscribe to trajectory commands from brain
        self.create_subscription(
            TrajectoryCommandMsg,
            'brain/trajectory_command',
            self.recv_trajectory_command,
            10
        )
        self.logger.info("Waiting for a /joint_commands subscriber...")
        while(not self.count_subscribers('/joint_commands')):
            pass

        # Create a timer to keep calculating/sending commands.
        self.dt           = 1 / RATE
        self.timer     = self.create_timer(self.dt, self.update)
        self.logger.info("Sending commands with dt of %f seconds (%fHz)" %
                               (self.timer.timer_period_ns * 1e-9, RATE))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    # Grab a single feedback - DO NOT CALL THIS REPEATEDLY!
    def grabfbk(self):
        # Create a temporary handler to grab the position.
        def cb(fbkmsg):
            self.grabpos   = list(fbkmsg.position)
            self.grabready = True

        # Temporarily subscribe to get just one message.
        sub = self.create_subscription(JointState, '/joint_states', cb, 1)
        self.grabready = False
        while not self.grabready:
            rclpy.spin_once(self)
        self.destroy_subscription(sub)

        # Return the values.
        return self.grabpos

    # Send a command.
    def sendcmd(self, pos, vel, eff = []):
        # Build up the message and publish.
        cmdmsg = JointState()
        cmdmsg.header.stamp    = self.get_clock().now().to_msg()
        cmdmsg.header.frame_id = 'world'
        cmdmsg.name            = JOINT_NAMES
        cmdmsg.position        = [float(v) for v in pos]
        cmdmsg.velocity        = [float(v) for v in vel]
        cmdmsg.effort          = [float(v) for v in eff]
        self.pubcmd.publish(cmdmsg)
        self.logger.debug(
            f"[PUB /joint_commands] pos={[round(v, 4) for v in pos]}"
            f" vel={[round(v, 4) for v in vel]}"
            f" eff={[round(v, 4) for v in eff]}"
        )

    def get_t(self):
        now = self.get_clock().now()
        return (now - self.start_time).nanoseconds * 1e-9

    def publish_trajectory_complete(self):
        """Publish trajectory completion to brain."""
        msg = TrajectoryCompleteMsg()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.states_executed = self.states_executed
        self.pub_trajectory_complete.publish(msg)
        self.logger.debug(f"Published trajectory complete: {self.states_executed} states executed")

    def publish_contact(self, contact_type: int = ContactMsg.CONTACT_COLLISION):
        """Publish contact/collision event to brain."""
        msg = ContactMsg()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.contact_type = contact_type

        # Diagnostic info
        if self.qc is not None:
            msg.position_error = list(self.qc - self.q)
        else:
            msg.position_error = [0.0] * len(JOINT_NAMES)

        if self.qdc is not None:
            msg.velocity_error = list(self.qdc - self.qd)
        else:
            msg.velocity_error = [0.0] * len(JOINT_NAMES)

        if self.tauc is not None:
            msg.effort_error = list(self.tauc - self.tau)
        else:
            msg.effort_error = [0.0] * len(JOINT_NAMES)

        msg.q_actual = list(self.q)
        msg.qd_actual = list(self.qd)
        msg.states_remaining = len(self.trajectory.trajectory_states)

        self.pub_contact.publish(msg)
        self.logger.info(f"Published contact: type={contact_type}")

    def publish_grip_failure(self):
        """Publish grip failure event to brain."""
        msg = GripFailureMsg()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.gripper_position = float(self.q[GRIPPER_JOINT_INDEX])
        msg.states_remaining = len(self.trajectory.trajectory_states)
        self.pub_grip_failure.publish(msg)
        self.logger.debug(
            f"Published grip failure: gripper_pos={msg.gripper_position:.4f}"
            f" states_remaining={msg.states_remaining}"
        )

    def recv_brain_heartbeat(self, msg: Bool):
        """Callback for brain heartbeat."""
        was_online = self.is_brain_online
        self.is_brain_online = True
        self.brain_last_seen = self.get_t()
        self.logger.debug(
            f"[RECV brain/heartbeat] t={self.brain_last_seen:.4f}"
        )
        if not was_online:
            self.logger.info("Brain is now online")

    def recv_detector_heartbeat(self, msg: Bool):
        """Callback for detector heartbeat."""
        was_online = self.is_detector_online
        self.is_detector_online = True
        self.detector_last_seen = self.get_t()
        self.logger.debug(
            f"[RECV detector/heartbeat] t={self.detector_last_seen:.4f}"
        )
        if not was_online:
            self.logger.info("Detector is now online")

    def heartbeat_tick(self):
        """Publish heartbeat and check for timed-out nodes."""
        t = self.get_t()

        # Publish our heartbeat
        self.pub_heartbeat.publish(Bool(data=True))
        self.logger.debug(f"[PUB manipulator/heartbeat] t={t:.4f}")

        # Check for timed-out nodes
        if self.is_brain_online and self.brain_last_seen is not None:
            if t - self.brain_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Brain went offline")
                self.is_brain_online = False

        if self.is_detector_online and self.detector_last_seen is not None:
            if t - self.detector_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Detector went offline")
                self.is_detector_online = False

    ######################################################################
    # Handlers

    # Receive actual state - called repeatedly by incoming messages.
    def recvact(self, msg):
        self.logger.debug(
            f"[RECV /joint_states] pos={[round(v, 4) for v in msg.position]}"
            f" vel={[round(v, 4) for v in msg.velocity]}"
        )
        # Save the actual states (raw radians for control loop).
        self.q = np.array(msg.position)
        self.qd = np.array(msg.velocity)
        self.tau = np.array(msg.effort)
        # self.logger.info(f"Received joint states: q={self.q}, qd={self.qd}, tau={self.tau}")

        # Publish viz joint states with gripper converted to prismatic meters
        viz_msg = JointState()
        viz_msg.header = msg.header
        viz_msg.name = list(msg.name)
        viz_msg.position = list(msg.position)
        viz_msg.velocity = list(msg.velocity)
        viz_msg.effort = list(msg.effort)
        if len(viz_msg.position) > GRIPPER_JOINT_INDEX:
            viz_msg.position[GRIPPER_JOINT_INDEX] = gripper_rad_to_meters(
                msg.position[GRIPPER_JOINT_INDEX]
            )
        self.pub_joint_states_viz.publish(viz_msg)
        self.logger.debug(
            f"[PUB /joint_states_viz]"
            f" pos={[round(v, 4) for v in viz_msg.position]}"
        )

    def recv_trajectory_command(self, msg: TrajectoryCommandMsg):
        """
        Receive trajectory command from brain with queue operation type.

        Supports three command types:
        - COMMAND_REPLACE: Clear queue and add new states
        - COMMAND_APPEND_FRONT: Add states to front of queue
        - COMMAND_APPEND_BACK: Add states to end of queue
        """
        if not msg.states:
            self.logger.warn("Received empty trajectory command")
            return

        # Convert messages to TrajectoryState objects
        # TODO
        states_to_add = []
        for state_msg in msg.states:
            state = TrajectoryState(
                final_state=ManipulatorState(
                    q=np.array(state_msg.q),
                    qd=np.array(state_msg.qd)
                ),
                min_duration=state_msg.min_duration,
                delay_before=state_msg.delay_before,
                delay_after=state_msg.delay_after,
            )
            states_to_add.append(state)
            self.logger.debug(
                f"  state: q={[round(v, 4) for v in state_msg.q]}"
                f" dur={state_msg.min_duration}"
                f" delay_before={state_msg.delay_before}"
                f" delay_after={state_msg.delay_after}"
            )

        # Execute based on command type
        if msg.command == TrajectoryCommandMsg.COMMAND_REPLACE:
            self.logger.debug(f"REPLACE: Clearing queue, adding {len(states_to_add)} states")
            self.trajectory.clear_states(self.q)
            self.states_executed = 0
            self.trajectory.add_states(states_to_add, prioritize=False)

        elif msg.command == TrajectoryCommandMsg.COMMAND_APPEND_FRONT:
            self.logger.debug(f"APPEND_FRONT: Adding {len(states_to_add)} states to front")
            self.trajectory.add_states(states_to_add, prioritize=True)

        elif msg.command == TrajectoryCommandMsg.COMMAND_APPEND_BACK:
            self.logger.debug(f"APPEND_BACK: Adding {len(states_to_add)} states to back")
            self.trajectory.add_states(states_to_add, prioritize=False)

        else:
            self.logger.error(f"Unknown command type: {msg.command}")
            return

        self.executing_trajectory = True
        self.was_executing = True
        

    def gravity(self, q: np.ndarray):
        tau = self.weight_model.compute_gravity_torques(q) # , self.logger)
        t = self.get_t()
        # Scale gravity torques up over the startup duration to prevent sudden jolts
        if t < STARTUP_GRAV_DURATION:
            scale = t / STARTUP_GRAV_DURATION
            tau *= scale
        return tau

    def collision_detection(self, t: float):
        def _get_error_thresholds():
            # return POSITION_ERROR_THRESHOLD, VELOCITY_ERROR_THRESHOLD, EFFORT_ERROR_THRESHOLD
            
            # make effort error threshold dynamic based on joint speeds
            vel_norm = np.linalg.norm(self.qd)
            dynamic_position_threshold = POSITION_ERROR_THRESHOLD + (0.2 * vel_norm)
            dynamic_velocity_threshold = VELOCITY_ERROR_THRESHOLD + (0.3 * vel_norm)
            dynamic_effort_threshold = EFFORT_ERROR_THRESHOLD + (0.75 * vel_norm)
            return dynamic_position_threshold, dynamic_velocity_threshold, dynamic_effort_threshold
        
        
        # Collision detection
        if COLLISION_DETECTION \
          and self.qc is not None and self.qdc is not None and self.tauc is not None:
            p_th, v_th, e_th = _get_error_thresholds()
            pos_error = np.linalg.norm(self.qc - self.q) > p_th
            vel_error = np.linalg.norm(self.qdc - self.qd) > v_th
            eff_error = np.linalg.norm(self.tauc - self.tau) > e_th
            # eff_error = False
            
            # self.logger.info(
            #     f"Position Error: {np.linalg.norm(self.qc - self.q):.2f} (th={p_th:.2f}), "
            #     f"Velocity Error: {np.linalg.norm(self.qdc - self.qd):.2f} (th={v_th:.2f}), "
            #     f"Effort Error: {np.linalg.norm(self.tauc - self.tau):.2f} (th={e_th:.2f})"
            # )
            if pos_error or vel_error or eff_error:
                if pos_error:
                    self.logger.info(f"Position error: {np.linalg.norm(self.qc - self.q)}")
                elif vel_error:
                    self.logger.info(f"Velocity error: {np.linalg.norm(self.qdc - self.qd)}")
                else:
                    self.logger.info(f"Effort error: {np.linalg.norm(self.tauc - self.tau)}")
                self.logger.info("Collision detected! Clearing trajectory.")
                self.trajectory.clear_states(self.q)

                if self.is_brain_online:
                    # Let brain handle recovery
                    self.publish_contact(ContactMsg.CONTACT_COLLISION)
                else:
                    # Brain offline - handle recovery locally
                    self.logger.info("Brain offline, adding recovery trajectory locally")
                    self.trajectory.add_state(
                        TrajectoryState(
                            final_state=ManipulatorState(q=Q_READY.copy()),
                            delay_before=COLLISION_WAIT_DURATION,
                            min_duration=DURATION,
                        ),
                    )

                self.executing_trajectory = False
                self.was_executing = False

    # Timer (100Hz) update.
    def update(self):
        t = self.get_t()

        # Loop gap detection
        if self._last_update_t is not None:
            loop_dt = t - self._last_update_t
            if loop_dt > 0.050:
                self.logger.warn(
                    f"[LOOP GAP] update() dt={loop_dt:.4f}s"
                    f" (expected ~0.01s)"
                )
        self._last_update_t = t

        # Check if ready to receive objects again
        if len(self.trajectory.trajectory_states) == 0:
            if self.was_executing:
                # Trajectory just completed
                self.publish_trajectory_complete()
                self.was_executing = False
            self.executing_trajectory = False

        # Track states executed by checking queue length before/after update
        queue_len_before = len(self.trajectory.trajectory_states)

        # Apply collision detection
        self.collision_detection(t)

        # Get the next command from the trajectory
        q, qd = self.trajectory.get_update(t)

        # Check for grip failure (commanded closed + holding state + fully closed = no object)
        if self.trajectory.check_grip_failure(self.q):
            self.publish_grip_failure()
            
            # self.trajectory.clear_states(self.q)
            # self.executing_trajectory = False
            # self.was_executing = False
            # q, qd = self.trajectory.get_update(t)

        # Count completed states
        queue_len_after = len(self.trajectory.trajectory_states)
        if queue_len_after < queue_len_before:
            self.states_executed += (queue_len_before - queue_len_after)
            
        # Apply gravity compensation
        tau = self.gravity(self.q)
        
        # Store commands
        self.qc = q if len(q) > 0 else None
        self.qdc = qd if len(qd) > 0 else None
        self.tauc = tau if len(tau) > 0 else None
        
        # Force gripper to be closed
        # q[-1] = -0.5
        
        # Limp arm for gravity testing
        if TEST_GRAVITY:
            q = np.array([])
            qd = np.array([])

        # Limp arm for gripper testing, but hold wrist roll at 0
        if TEST_GRIPPER:
            q = np.full(NUM_DOFS, np.nan)
            qd = np.full(NUM_DOFS, np.nan)
            roll_idx = JOINT_NAMES.index("wrist_roll")
            q[roll_idx] = 0.0
            qd[roll_idx] = 0.0
            tau[GRIPPER_JOINT_INDEX] = TEST_GRIPPER_EFFORT
        
        # Send commands
        self.sendcmd(q, qd, tau)
        self.logger.debug(
            f"[UPDATE t={t:.4f}]"
            f" q_cmd={[round(v, 4) for v in q]}"
            f" queue_len={len(self.trajectory.trajectory_states)}"
            f" executing={self.executing_trajectory}"
        )

#
#   Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Instantiate the DEMO node.
    node = ManipulatorNode('manipulator', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the node is complete
    # (as signaled by the future object).
    rclpy.spin_until_future_complete(node, future)

    # Report the reason for shutting down.
    if future.done():
        node.logger.info("Stopping: " + future.result())
    else:
        node.logger.info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    node.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()

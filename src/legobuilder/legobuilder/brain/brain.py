"""
Brain node for legobuilder.
Central coordinator between perception (Detector) and action (Manipulator).
Thin ROS layer: subscriptions, publishers, heartbeats.
Delegates build logic to BuildPipeline and serialization to ros_bridge.
"""

import rclpy
import numpy as np
from rclpy.node import Node

import cv_bridge
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool

from legobuilder_interfaces.msg import (
    ContourInfoArray,
    TrajectoryCommandMsg,
    TrajectoryCompleteMsg,
    ContactMsg,
    GripFailureMsg,
    PointCommandMsg,
    IKRequestMsg,
    IKResponseMsg,
    ScanRequestMsg,
    GripCheckRequestMsg,
    GripCheckResponseMsg,
)

from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.kinematics.kinematic_chain import KinematicChain
from legobuilder.kinematics.block_manipulator import ManipulatorState, BlockManipulator

from legobuilder.config import (
    Q_READY,
    JOINT_NAMES,
    CAMERA_JOINT_NAMES,
    HEARTBEAT_RATE,
    HEARTBEAT_TIMEOUT,
    GRIPPER_JOINT_INDEX,
    GRIPPER_MOTOR_CLOSED_RAD,
    STRUCTURE_BUILD_DEMO,
    EE_DEPTH_SCAN,
    SCAN_INTERVAL,
    VISUAL_GRIP_CHECK,
)

from legobuilder.brain.process import BrainProcessor
from legobuilder.brain.block_structure import BlockStructure
from legobuilder.brain.build_pipeline import BuildPipeline
from legobuilder.brain import ros_bridge


class BrainNode(Node):
    """
    Brain node that coordinates perception and action.
    Handles ROS communication; delegates build logic to BuildPipeline.
    """

    def __init__(self, name):
        super().__init__(name)

        self.logger = self.get_logger()
        self.clock = self.get_clock()
        self.start_time = self.clock.now()

        # ── Kinematic chains ──────────────────────────────────────────
        tip_chain = KinematicChain(self, "world", "tip", JOINT_NAMES)
        camera_chain = KinematicChain(self, "world", "camera_optical_frame", CAMERA_JOINT_NAMES)
        self.block_manipulator = BlockManipulator(tip_chain, camera_chain)

        # ── Perception processor ──────────────────────────────────────
        self.processor = BrainProcessor(
            logger=self.logger,
            get_t_func=self.get_t,
        )

        # ── Block structure ───────────────────────────────────────────
        structure = None
        if STRUCTURE_BUILD_DEMO:
            structure = BlockStructure.from_json(
                filename='src/legobuilder/assemblies/flower.json',
                origin=np.array([0.3, 0.30, 0.0]),
                roll=0.0,
                logger=self.logger,
            )

        # ── Build pipeline (state machine) ────────────────────────────
        self._ik_request_counter = 0
        self.pipeline = BuildPipeline(
            send_ik_request_fn=self._send_ik_request,
            publish_trajectory_fn=self._publish_trajectory,
            request_grip_check_fn=self._request_grip_check,
            create_timer_fn=self.create_timer,
            destroy_timer_fn=self.destroy_timer,
            get_t_fn=self.get_t,
            fkin_all_fn=lambda q: self.block_manipulator.fkin_all(q, recompute=True),
            structure=structure,
            logger=self.logger,
        )

        # ── Node online status ────────────────────────────────────────
        self.is_manipulator_online = False
        self.is_detector_online = False
        self.is_ik_solver_online = False
        self.manipulator_last_seen = None
        self.detector_last_seen = None
        self.ik_solver_last_seen = None

        # ── Joint state ───────────────────────────────────────────────
        self._current_q = None
        self.create_subscription(JointState, '/joint_states', self._recv_joint_states, 1)

        # ── Heartbeats ────────────────────────────────────────────────
        self.pub_heartbeat = self.create_publisher(Bool, name + '/heartbeat', 10)
        self.create_subscription(Bool, 'manipulator/heartbeat', self.recv_manipulator_heartbeat, 10)
        self.create_subscription(Bool, 'detector/heartbeat', self.recv_detector_heartbeat, 10)
        self.create_subscription(Bool, 'ik_solver/heartbeat', self.recv_ik_solver_heartbeat, 10)
        self.create_timer(1.0 / HEARTBEAT_RATE, self.heartbeat_tick)

        # ── Publishers ────────────────────────────────────────────────
        self.pub_trajectory_command = self.create_publisher(
            TrajectoryCommandMsg, name + '/trajectory_command', 10)
        self.pub_ik_request = self.create_publisher(
            IKRequestMsg, 'brain/ik_request', 10)

        # ── Visual grip check (conditional) ───────────────────────────
        self.pub_grip_check_request = None
        if VISUAL_GRIP_CHECK:
            self.pub_grip_check_request = self.create_publisher(
                GripCheckRequestMsg, name + '/grip_check_request', 10)
            self.create_subscription(
                GripCheckResponseMsg, 'detector/grip_check_response',
                self._recv_grip_check_response, 10)

        # ── Subscribers ───────────────────────────────────────────────
        self.create_subscription(IKResponseMsg, 'ik_solver/ik_response', self.recv_ik_response, 10)
        self.create_subscription(ContourInfoArray, 'detector/contour_info', self.recv_contours, 10)
        self.create_subscription(TrajectoryCompleteMsg, 'manipulator/trajectory_complete', self.recv_trajectory_complete, 10)
        self.create_subscription(ContactMsg, 'manipulator/contact', self.recv_contact, 10)
        self.create_subscription(GripFailureMsg, 'manipulator/grip_failure', self.recv_grip_failure, 10)
        self.create_subscription(PointCommandMsg, '/point', self.recvpoint, 10)

        # ── Detections visualization ──────────────────────────────────
        self.bridge = cv_bridge.CvBridge()
        self.pub_detections = self.create_publisher(Image, name + '/detections', 3)

        # ── 3D World Mapping (scan triggering) ────────────────────────
        if EE_DEPTH_SCAN:
            self._scan_count = 0
            self.pub_scan_request = self.create_publisher(ScanRequestMsg, name + '/scan_request', 10)
            self.create_timer(SCAN_INTERVAL, self._scan_callback)

        self.logger.info("Brain node initialized and running...")

    # ── Time helper ───────────────────────────────────────────────────

    def get_t(self):
        """Get current time in seconds since node start."""
        now = self.clock.now()
        return (now - self.start_time).nanoseconds * 1e-9

    # ── ROS bridge wrappers (thin: serialize + publish) ───────────────

    def _send_ik_request(self, trajectory_states, request_type):
        """Build IK request message via ros_bridge and publish."""
        self._ik_request_counter += 1
        request_id = f"ik_{self._ik_request_counter}"
        msg = ros_bridge.build_ik_request(
            trajectory_states, request_type, request_id,
            self.clock.now().to_msg(),
        )
        self.pub_ik_request.publish(msg)
        return request_id

    def _publish_trajectory(self, states, command):
        """Build trajectory command via ros_bridge and publish."""
        msg = ros_bridge.build_trajectory_command(
            states, command, self.clock.now().to_msg(),
        )
        cmd_name = {0: 'APPEND_FRONT', 1: 'APPEND_BACK', 2: 'REPLACE'}.get(
            command, f'UNKNOWN({command})')
        self.logger.debug(f"[PUB brain/trajectory_command] cmd={cmd_name} n_states={len(states)}")
        self.pub_trajectory_command.publish(msg)

    def _request_grip_check(self):
        """Send grip check request. Returns request_id or None if unavailable."""
        if self.pub_grip_check_request is None or not self.is_detector_online:
            return None
        self.pipeline._grip_check_counter += 1
        request_id = f"grip_{self.pipeline._grip_check_counter}"
        msg = ros_bridge.build_grip_check_request(
            request_id, self.clock.now().to_msg())
        self.pub_grip_check_request.publish(msg)
        return request_id

    # ── Heartbeats ────────────────────────────────────────────────────

    def recv_manipulator_heartbeat(self, msg: Bool):
        was_online = self.is_manipulator_online
        self.is_manipulator_online = True
        self.manipulator_last_seen = self.get_t()
        if not was_online:
            self.logger.info("Manipulator is now online")

    def recv_detector_heartbeat(self, msg: Bool):
        was_online = self.is_detector_online
        self.is_detector_online = True
        self.detector_last_seen = self.get_t()
        if not was_online:
            self.logger.info("Detector is now online")

    def recv_ik_solver_heartbeat(self, msg: Bool):
        was_online = self.is_ik_solver_online
        self.is_ik_solver_online = True
        self.ik_solver_last_seen = self.get_t()
        if not was_online:
            self.logger.info("IK Solver is now online")

    def heartbeat_tick(self):
        t = self.get_t()
        self.pub_heartbeat.publish(Bool(data=True))
        if self.is_manipulator_online and self.manipulator_last_seen is not None:
            if t - self.manipulator_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Manipulator went offline")
                self.is_manipulator_online = False
        if self.is_detector_online and self.detector_last_seen is not None:
            if t - self.detector_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Detector went offline")
                self.is_detector_online = False
        if self.is_ik_solver_online and self.ik_solver_last_seen is not None:
            if t - self.ik_solver_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("IK Solver went offline")
                self.is_ik_solver_online = False

    # ── Joint state ───────────────────────────────────────────────────

    def _recv_joint_states(self, msg: JointState):
        self._current_q = np.array(msg.position)
        self.pipeline._last_q = self._current_q

    # ── 3D World Mapping ──────────────────────────────────────────────

    def _scan_callback(self):
        if self.pipeline.executing_trajectory or self._current_q is None:
            return
        T_world_camera = self.block_manipulator.get_camera_transform(self._current_q, recompute=True)
        msg = ros_bridge.build_scan_request(
            str(self._scan_count), T_world_camera, self.clock.now().to_msg())
        self.pub_scan_request.publish(msg)
        self._scan_count += 1

    # ── Pipeline callbacks (thin dispatch to BuildPipeline) ───────────

    def recv_trajectory_complete(self, msg: TrajectoryCompleteMsg):
        self.pipeline.on_trajectory_complete(msg.states_executed)

    def recv_contours(self, msg: ContourInfoArray):
        """Run perception, publish visualization, delegate to pipeline."""
        objects = self.processor.convert_contour_msgs_to_objects(msg.contours)
        detected_objects = self.processor.process_objects(objects)

        det_img = self.processor.object_processor.render_detections(detected_objects)
        self.pub_detections.publish(self.bridge.cv2_to_imgmsg(det_img, 'rgb8'))

        self.pipeline.on_new_detections(
            detected_objects,
            self.is_manipulator_online and self.is_ik_solver_online,
        )

    def recv_ik_response(self, msg: IKResponseMsg):
        self.pipeline.on_ik_response(
            msg.request_id, msg.request_type, msg.success, msg.q_solutions)

    def recv_contact(self, msg: ContactMsg):
        self.logger.info(f"Contact detected: type={msg.contact_type}")
        self.logger.info(f"Position error: {list(msg.position_error)}")
        self.pipeline.on_contact(self._current_q)

    def recv_grip_failure(self, msg: GripFailureMsg):
        # return # TEMP: ignore grip failures to avoid spamming logs when running in sim
        self.logger.debug(
            f"Grip failure: gripper_pos={msg.gripper_position:.4f}"
            f" states_remaining={msg.states_remaining}")
        self.pipeline.on_grip_failure(msg.gripper_position, self._current_q)

    def _recv_grip_check_response(self, msg: GripCheckResponseMsg):
        self.pipeline.on_grip_check_response(
            quality=msg.grip_quality,
            diagonal_score=msg.diagonal_score,
            height_score=msg.height_score,
            GRIP_NO_FRAME=GripCheckResponseMsg.GRIP_NO_FRAME,
            GRIP_DIAGONAL=GripCheckResponseMsg.GRIP_DIAGONAL,
            GRIP_PARTIAL=GripCheckResponseMsg.GRIP_PARTIAL,
            GRIP_LOW=GripCheckResponseMsg.GRIP_LOW,
            GRIP_HIGH=GripCheckResponseMsg.GRIP_HIGH,
            request_id=msg.request_id,
        )

    # ── Manual point command (testing) ────────────────────────────────

    def recvpoint(self, pointmsg):
        x = pointmsg.x
        y = pointmsg.y
        z = pointmsg.z
        tilt = pointmsg.t * np.pi / 180
        roll = pointmsg.r * np.pi / 180

        self.logger.info(
            f"Received point ({x}, {y}, {z})"
            f" tilt={pointmsg.t} roll={pointmsg.r}")

        above_block_state = ManipulatorState(
            p=np.array([x, y, 0.1]), o=np.array([tilt, roll]))
        q, qd = self.block_manipulator.ikin(above_block_state)
        if q is None:
            self.logger.error("IK failed for above-block position")
            return
        above_block_state.q = q
        above_block_state.qd = qd

        surround_block_state = ManipulatorState(
            p=np.array([x, y, 0.02]), o=np.array([tilt, roll]))
        q, qd = self.block_manipulator.ikin(surround_block_state)
        surround_block_state.q = q
        surround_block_state.qd = qd

        q_ready_with_close_grip = Q_READY.copy()
        q_ready_with_close_grip[GRIPPER_JOINT_INDEX] = GRIPPER_MOTOR_CLOSED_RAD
        up_state = ManipulatorState(
            q=q_ready_with_close_grip, qd=np.zeros(len(JOINT_NAMES)))

        above_block_state.close_gripper()

        self._publish_trajectory(
            [
                TrajectoryState(final_state=above_block_state, min_duration=4.0),
                TrajectoryState(final_state=surround_block_state, min_duration=2.0, delay_before=1.0),
                TrajectoryState(final_state=up_state, min_duration=4.0, delay_before=1.0),
                TrajectoryState(
                    final_state=ManipulatorState(q=Q_READY.copy(), qd=np.zeros(len(JOINT_NAMES))),
                    min_duration=4.0, delay_before=5.0),
            ],
            TrajectoryCommandMsg.COMMAND_REPLACE,
        )
        self.pipeline.executing_trajectory = True

    # ── Shutdown ──────────────────────────────────────────────────────

    def shutdown(self):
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

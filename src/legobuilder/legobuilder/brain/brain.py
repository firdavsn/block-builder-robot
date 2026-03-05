"""Brain node for legobuilder.

Central coordinator between perception (Detector) and action
(Manipulator).  Thin ROS layer: subscriptions, publishers,
heartbeats.  Delegates build logic to BuildPipeline and
serialization to ros_bridge.
"""

from collections import deque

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
    WorldmapDetectRequestMsg,
)

from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.kinematics.kinematic_chain import KinematicChain
from legobuilder.kinematics.block_manipulator import (
    ManipulatorState, BlockManipulator,
)

from legobuilder.config import (
    Q_READY,
    JOINT_NAMES,
    HEARTBEAT_RATE,
    HEARTBEAT_TIMEOUT,
    GRIPPER_JOINT_INDEX,
    GRIPPER_MOTOR_CLOSED_RAD,
    STRUCTURE_BUILD_DEMO,
    EE_DEPTH_SCAN,
    SCAN_INTERVAL,
    JOINT_STATE_BUFFER_DURATION,
    VISUAL_GRIP_CHECK,
    DIAGONAL_GRIP_MAX_RETRIES,
    ENABLE_IK_PRECOMPUTE,
    PLACEMENT_VERIFICATION,
)

from legobuilder.brain.object_proc import ObjectProcessor
from legobuilder.brain.block_structure import BlockStructure
from legobuilder.brain.build_pipeline import BuildPipeline
from legobuilder.brain.recovery import RecoveryHandler
from legobuilder.brain.precompute import PrecomputeManager
from legobuilder.brain.verification import PlacementVerifier
from legobuilder.brain import ros_bridge


class BrainNode(Node):
    """Central orchestrator ROS node for the legobuilder system.

    Connects detection, IK solving, and trajectory execution through
    ROS subscriptions and publishers.  All build logic is delegated
    to BuildPipeline; all message serialization is delegated to
    ros_bridge.

    Attributes
    ----------
    logger
        ROS logger instance.
    clock
        ROS clock.
    block_manipulator : BlockManipulator
        FK/IK wrapper for the arm and camera chains.
    object_processor : ObjectProcessor
        Handles buffering, clustering, and temporal stability.
    pipeline : BuildPipeline
        3-phase build state machine (grasp -> approach -> place).
    is_manipulator_online : bool
        True if manipulator heartbeat is recent.
    is_detector_online : bool
        True if detector heartbeat is recent.
    is_ik_solver_online : bool
        True if IK solver heartbeat is recent.
    """

    # ── Lifecycle ─────────────────────────────────────────────────────

    def __init__(self, name):
        """Initialize the brain node.

        Sets up kinematic chains, perception processor, block
        structure, build pipeline, heartbeats, publishers,
        subscribers, and optional depth scanning.

        Arguments
        ---------
        name : str
            ROS node name.
        """
        super().__init__(name)

        self.logger = self.get_logger()
        self.clock = self.get_clock()
        self.start_time = self.clock.now()

        # ── Kinematic chains ──────────────────────────────────────────
        tip_chain = KinematicChain(
            self, "world", "tip", JOINT_NAMES,
        )
        self.block_manipulator = BlockManipulator(tip_chain)

        # ── Object processor ──────────────────────────────────────────
        self.object_processor = ObjectProcessor(self.logger, self.get_t)

        # ── Block structure ───────────────────────────────────────────
        structure = None
        if STRUCTURE_BUILD_DEMO:
            structure = BlockStructure.from_json(
                filename='src/legobuilder/assemblies/flower.json',
                origin=np.array([0.3, 0.30, 0.0]),
                roll=0.0,
                logger=self.logger,
            )

        # ── Recovery handler ────────────────────────────────────────────
        self.recovery_handler = RecoveryHandler(
            send_ik_request_fn=self._send_ik_request,
            structure=structure,
            logger=self.logger,
            max_retries=DIAGONAL_GRIP_MAX_RETRIES,
        )

        # ── Precompute manager ─────────────────────────────────────────
        self.precompute_manager = PrecomputeManager(
            send_ik_request_fn=self._send_ik_request,
            structure=structure,
            logger=self.logger,
            enable_precompute=ENABLE_IK_PRECOMPUTE,
        )

        # ── Placement verifier ──────────────────────────────────────────
        self.placement_verifier = None
        if PLACEMENT_VERIFICATION and structure is not None:
            self.placement_verifier = PlacementVerifier(
                send_ik_request_fn=self._send_ik_request,
                publish_trajectory_fn=self._publish_trajectory,
                request_scan_fn=self._request_worldmap_scan,
                request_detect_fn=self._request_worldmap_detect,
                create_timer_fn=self.create_timer,
                destroy_timer_fn=self.destroy_timer,
                get_t_fn=self.get_t,
                structure=structure,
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
            fkin_all_fn=lambda q: (
                self.block_manipulator.fkin_all(q, recompute=True)
            ),
            structure=structure,
            logger=self.logger,
            recovery_handler=self.recovery_handler,
            precompute_manager=self.precompute_manager,
            verifier=self.placement_verifier,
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
        self._joint_history = deque()
        self.create_subscription(
            JointState, '/joint_states',
            self._recv_joint_states, 1,
        )

        # ── Heartbeats ────────────────────────────────────────────────
        self.pub_heartbeat = self.create_publisher(
            Bool, name + '/heartbeat', 10,
        )
        self.create_subscription(
            Bool, 'manipulator/heartbeat',
            self.recv_manipulator_heartbeat, 10,
        )
        self.create_subscription(
            Bool, 'detector/heartbeat',
            self.recv_detector_heartbeat, 10,
        )
        self.create_subscription(
            Bool, 'ik_solver/heartbeat',
            self.recv_ik_solver_heartbeat, 10,
        )
        self.create_timer(
            1.0 / HEARTBEAT_RATE, self.heartbeat_tick,
        )

        # ── Publishers ────────────────────────────────────────────────
        self.pub_trajectory_command = self.create_publisher(
            TrajectoryCommandMsg,
            name + '/trajectory_command', 10,
        )
        self.pub_ik_request = self.create_publisher(
            IKRequestMsg, 'brain/ik_request', 10,
        )

        # ── Visual grip check (conditional) ───────────────────────────
        self.pub_grip_check_request = None
        if VISUAL_GRIP_CHECK:
            self.pub_grip_check_request = self.create_publisher(
                GripCheckRequestMsg,
                name + '/grip_check_request', 10,
            )
            self.create_subscription(
                GripCheckResponseMsg,
                'detector/grip_check_response',
                self._recv_grip_check_response, 10,
            )

        # ── Subscribers ───────────────────────────────────────────────
        self.create_subscription(
            IKResponseMsg, 'ik_solver/ik_response',
            self.recv_ik_response, 10,
        )
        self.create_subscription(
            ContourInfoArray, 'detector/contour_info',
            self.recv_contours, 10,
        )
        self.create_subscription(
            TrajectoryCompleteMsg,
            'manipulator/trajectory_complete',
            self.recv_trajectory_complete, 10,
        )
        self.create_subscription(
            ContactMsg, 'manipulator/contact',
            self.recv_contact, 10,
        )
        self.create_subscription(
            GripFailureMsg, 'manipulator/grip_failure',
            self.recv_grip_failure, 10,
        )
        self.create_subscription(
            PointCommandMsg, '/point',
            self.recvpoint, 10,
        )

        # ── Detections visualization ──────────────────────────────────
        self.bridge = cv_bridge.CvBridge()
        self.pub_detections = self.create_publisher(
            Image, name + '/detections', 3,
        )

        # ── 3D World Mapping (scan triggering) ────────────────────────
        from std_msgs.msg import Bool as BoolMsg
        self.pub_pointcloud_rebuild = self.create_publisher(
            BoolMsg, name + '/pointcloud_rebuild', 10,
        )
        if EE_DEPTH_SCAN:
            self._scan_count = 0
            self.pub_worldmap_scan = self.create_publisher(
                ScanRequestMsg, name + '/worldmap_scan_request', 10,
            )
            self.pub_worldmap_detect = self.create_publisher(
                WorldmapDetectRequestMsg, name + '/worldmap_detect_request', 10,
            )
            self.create_timer(SCAN_INTERVAL, self._worldmap_scan_callback)

        # ── Worldmap contour detections (for placement verification) ──
        if PLACEMENT_VERIFICATION and EE_DEPTH_SCAN:
            self.create_subscription(
                ContourInfoArray,
                'detector/worldmap_contours',
                self._recv_worldmap_contours, 10,
            )

        self.logger.info("Brain node initialized and running...")

    def shutdown(self):
        """Release resources and destroy the ROS node."""
        self.destroy_node()

    # ── Time helper ───────────────────────────────────────────────────

    def get_t(self):
        """Return seconds elapsed since node start."""
        now = self.clock.now()
        return (now - self.start_time).nanoseconds * 1e-9

    # ── ROS bridge wrappers ───────────────────────────────────────────

    def _send_ik_request(self, trajectory_states, request_type):
        """Serialize and publish an IK request via ros_bridge."""
        self._ik_request_counter += 1
        request_id = f"ik_{self._ik_request_counter}"
        msg = ros_bridge.build_ik_request(
            trajectory_states, request_type, request_id,
            self.clock.now().to_msg(),
        )
        self.pub_ik_request.publish(msg)
        return request_id

    def _publish_trajectory(self, states, command):
        """Serialize and publish a trajectory command via ros_bridge."""
        msg = ros_bridge.build_trajectory_command(
            states, command, self.clock.now().to_msg(),
        )
        cmd_name = {
            0: 'APPEND_FRONT', 1: 'APPEND_BACK', 2: 'REPLACE',
        }.get(command, f'UNKNOWN({command})')
        self.logger.debug(
            f"[PUB brain/trajectory_command] "
            f"cmd={cmd_name} n_states={len(states)}"
        )
        self.pub_trajectory_command.publish(msg)

    def _request_grip_check(self):
        """Send a grip check request.

        Returns
        -------
        str or None
            Request ID, or None if publisher is unavailable.
        """
        if (self.pub_grip_check_request is None
                or not self.is_detector_online):
            return None
        self.pipeline._grip_check_counter += 1
        request_id = f"grip_{self.pipeline._grip_check_counter}"
        msg = ros_bridge.build_grip_check_request(
            request_id, self.clock.now().to_msg(),
        )
        self.pub_grip_check_request.publish(msg)
        return request_id

    # ── Heartbeats ────────────────────────────────────────────────────

    def recv_manipulator_heartbeat(self, msg: Bool):
        """Update manipulator online status from heartbeat."""
        was_online = self.is_manipulator_online
        self.is_manipulator_online = True
        self.manipulator_last_seen = self.get_t()
        if not was_online:
            self.logger.info("Manipulator is now online")

    def recv_detector_heartbeat(self, msg: Bool):
        """Update detector online status from heartbeat."""
        was_online = self.is_detector_online
        self.is_detector_online = True
        self.detector_last_seen = self.get_t()
        if not was_online:
            self.logger.info("Detector is now online")

    def recv_ik_solver_heartbeat(self, msg: Bool):
        """Update IK solver online status from heartbeat."""
        was_online = self.is_ik_solver_online
        self.is_ik_solver_online = True
        self.ik_solver_last_seen = self.get_t()
        if not was_online:
            self.logger.info("IK Solver is now online")

    def heartbeat_tick(self):
        """Publish own heartbeat and check peer timeouts."""
        t = self.get_t()
        self.pub_heartbeat.publish(Bool(data=True))
        if (self.is_manipulator_online
                and self.manipulator_last_seen is not None):
            if t - self.manipulator_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Manipulator went offline")
                self.is_manipulator_online = False
        if (self.is_detector_online
                and self.detector_last_seen is not None):
            if t - self.detector_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Detector went offline")
                self.is_detector_online = False
        if (self.is_ik_solver_online
                and self.ik_solver_last_seen is not None):
            if t - self.ik_solver_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("IK Solver went offline")
                self.is_ik_solver_online = False

    # ── Joint state ───────────────────────────────────────────────────

    def _recv_joint_states(self, msg: JointState):
        """Cache current joint angles and forward to pipeline."""
        self._current_q = np.array(msg.position)
        self.pipeline._last_q = self._current_q
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        qd = np.array(msg.velocity)
        self._joint_history.append((stamp, self._current_q, qd))
        cutoff = stamp - JOINT_STATE_BUFFER_DURATION
        while self._joint_history and self._joint_history[0][0] < cutoff:
            self._joint_history.popleft()

    # ── 3D World Mapping ──────────────────────────────────────────────

    def _signal_pointcloud_rebuild(self):
        """Signal the detector to rebuild its cached PointCloud."""
        from std_msgs.msg import Bool as BoolMsg
        msg = BoolMsg()
        msg.data = True
        self.pub_pointcloud_rebuild.publish(msg)

    def _worldmap_scan_callback(self):
        """Periodically trigger the detector to integrate a depth scan."""
        if self.pipeline.executing_trajectory:
            return
        # Don't auto-scan during verification (verifier has its own timer)
        if (self.pipeline._build_phase in ('verify', 'recovery')
                and self.placement_verifier is not None
                and self.placement_verifier.is_active):
            return
        msg = ScanRequestMsg()
        msg.request_id = str(self._scan_count)
        msg.header.stamp = self.clock.now().to_msg()
        self.pub_worldmap_scan.publish(msg)
        self._scan_count += 1
        self._signal_pointcloud_rebuild()

    def _request_worldmap_scan(self):
        """Request a single worldmap scan (injectable into verifier)."""
        if not hasattr(self, 'pub_worldmap_scan'):
            return
        self._scan_count += 1
        msg = ScanRequestMsg()
        msg.request_id = str(self._scan_count)
        msg.header.stamp = self.clock.now().to_msg()
        self.pub_worldmap_scan.publish(msg)
        self._signal_pointcloud_rebuild()

    def _request_worldmap_detect(self, source: int = 0):
        """Request worldmap contour detection (injectable into verifier).

        source: WorldmapDetectRequestMsg.SOURCE_ACCUMULATED (0) or
                WorldmapDetectRequestMsg.SOURCE_LATEST_SCAN (1)
        """
        if not hasattr(self, 'pub_worldmap_detect'):
            return
        msg = WorldmapDetectRequestMsg()
        msg.source = source
        self.pub_worldmap_detect.publish(msg)

    def _recv_worldmap_contours(self, msg: ContourInfoArray):
        """Forward worldmap contour detections to the verifier."""
        if (self.placement_verifier is None
                or not self.placement_verifier.is_active):
            return

        objects = ros_bridge.convert_contour_msgs_to_objects(
            msg.contours, self.get_t(), self.logger,
        )
        self.placement_verifier.on_worldmap_detections(objects)

    # ── Pipeline callbacks ────────────────────────────────────────────

    def recv_trajectory_complete(self, msg: TrajectoryCompleteMsg):
        """Forward trajectory completion to the pipeline."""
        self.pipeline.on_trajectory_complete(msg.states_executed)
        self._signal_pointcloud_rebuild()

    def recv_contours(self, msg: ContourInfoArray):
        """Run perception, publish visualization, delegate to pipeline."""
        objects = ros_bridge.convert_contour_msgs_to_objects(
            msg.contours, self.get_t(), self.logger
        )
        detected_objects = self.object_processor.process_contours(objects)

        det_img = self.object_processor.render_detections(
            detected_objects,
        )
        self.pub_detections.publish(
            self.bridge.cv2_to_imgmsg(det_img, 'rgb8'),
        )

        self.pipeline.on_new_detections(
            detected_objects,
            self.is_manipulator_online and self.is_ik_solver_online,
        )

    def recv_ik_response(self, msg: IKResponseMsg):
        """Forward IK response to the pipeline."""
        self.pipeline.on_ik_response(
            msg.request_id, msg.request_type,
            msg.success, msg.q_solutions,
        )

    def recv_contact(self, msg: ContactMsg):
        """Forward contact event to the pipeline."""
        self.logger.info(
            f"Contact detected: type={msg.contact_type}"
        )
        self.logger.info(
            f"Position error: {list(msg.position_error)}"
        )
        self.pipeline.on_contact(self._current_q)

    def recv_grip_failure(self, msg: GripFailureMsg):
        """Forward grip failure to the pipeline."""
        # return  # TEMP: ignore grip failures in sim
        self.logger.debug(
            f"Grip failure: "
            f"gripper_pos={msg.gripper_position:.4f}"
            f" states_remaining={msg.states_remaining}"
        )
        self.pipeline.on_grip_failure(
            msg.gripper_position, self._current_q,
        )

    def _recv_grip_check_response(self, msg: GripCheckResponseMsg):
        """Forward visual grip check response to the pipeline."""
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
        """Execute a manual point-to-point trajectory for testing.

        Moves the arm above the specified XYZ, descends, closes
        the gripper, lifts, then returns to Q_READY.

        Arguments
        ---------
        pointmsg : PointCommandMsg
            Target position and orientation (degrees).
        """
        x = pointmsg.x
        y = pointmsg.y
        z = pointmsg.z
        tilt = pointmsg.t * np.pi / 180
        roll = pointmsg.r * np.pi / 180

        self.logger.info(
            f"Received point ({x}, {y}, {z})"
            f" tilt={pointmsg.t} roll={pointmsg.r}"
        )

        above_block_state = ManipulatorState(
            p=np.array([x, y, 0.1]),
            o=np.array([tilt, roll]),
        )
        q, qd = self.block_manipulator.ikin(above_block_state)
        if q is None:
            self.logger.error(
                "IK failed for above-block position"
            )
            return
        above_block_state.q = q
        above_block_state.qd = qd

        surround_block_state = ManipulatorState(
            p=np.array([x, y, 0.02]),
            o=np.array([tilt, roll]),
        )
        q, qd = self.block_manipulator.ikin(surround_block_state)
        surround_block_state.q = q
        surround_block_state.qd = qd

        q_ready_with_close_grip = Q_READY.copy()
        q_ready_with_close_grip[GRIPPER_JOINT_INDEX] = (
            GRIPPER_MOTOR_CLOSED_RAD
        )
        up_state = ManipulatorState(
            q=q_ready_with_close_grip,
            qd=np.zeros(len(JOINT_NAMES)),
        )

        above_block_state.close_gripper()

        self._publish_trajectory(
            [
                TrajectoryState(
                    final_state=above_block_state,
                    min_duration=4.0,
                ),
                TrajectoryState(
                    final_state=surround_block_state,
                    min_duration=2.0, delay_before=1.0,
                ),
                TrajectoryState(
                    final_state=up_state,
                    min_duration=4.0, delay_before=1.0,
                ),
                TrajectoryState(
                    final_state=ManipulatorState(
                        q=Q_READY.copy(),
                        qd=np.zeros(len(JOINT_NAMES)),
                    ),
                    min_duration=4.0, delay_before=5.0,
                ),
            ],
            TrajectoryCommandMsg.COMMAND_REPLACE,
        )
        self.pipeline.executing_trajectory = True


def main(args=None):
    """Spin the brain node until interrupted."""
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

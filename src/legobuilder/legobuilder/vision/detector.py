"""Detector ROS node for camera-based block detection and 3D mapping.

Subscribes to the overhead camera image topic, runs the detection
pipeline (HSV filtering, contour extraction, shape classification),
and publishes detected contour info to the brain node.  Also manages
3D world mapping via depth camera point clouds and visual grip quality
checks via the external depth estimation server.
"""

import rclpy
import cv_bridge
import numpy as np

from collections import deque
from rclpy.node import Node
from std_msgs.msg import Bool
from sensor_msgs.msg import Image, JointState, PointCloud2
from visualization_msgs.msg import MarkerArray

from legobuilder.vision.detection import Detector, DetectorConfig
from legobuilder.vision.world_map import WorldMap
from legobuilder.vision import ros_bridge as det_ros_bridge
from legobuilder.vision import grip_check_handler
from legobuilder.kinematics.kinematic_chain import KinematicChain
from legobuilder.kinematics.transform_utils import T_from_Rp
from legobuilder.config import (
    HEARTBEAT_RATE, HEARTBEAT_TIMEOUT, WorldMapConfig,
    VISUAL_GRIP_CHECK, DEPTH_ANYTHING_MODEL_ID,
    DEPTH_SERVER_URL, TEST_GRIPPER,
    ENABLE_POINTCLOUD_CACHING,
    ENABLE_CAMERA_FUSION,
    BLOCK_SIZE,
    CAMERA_JOINT_NAMES,
    JOINT_STATE_BUFFER_DURATION,
)
from legobuilder_interfaces.msg import (
    ContourInfoArray, ScanRequestMsg,
    GripCheckRequestMsg, GripCheckResponseMsg,
    WorldmapDetectRequestMsg,
)


class DetectorNode(Node):
    """ROS 2 node wrapping the detection pipeline and 3D world map.

    Processes overhead camera images at frame rate, extracts block
    contours via the Detector pipeline, and publishes
    ContourInfoArray messages for the brain node.  Also integrates
    end-effector depth camera point clouds into a probabilistic 3D
    world map and handles visual grip quality checks.

    Attributes
    ----------
    detector : Detector
        Core detection pipeline instance.
    world_map : WorldMap
        Probabilistic 3D voxel map built from depth scans.
    bridge : cv_bridge.CvBridge
        ROS image message converter.
    logger
        ROS logger instance.
    clock
        ROS clock for timestamping.
    start_time
        Node start time for elapsed-time computation.
    is_brain_online : bool
        Whether the brain node heartbeat is active.
    is_manipulator_online : bool
        Whether the manipulator node heartbeat is active.
    pub_contours
        Publisher for detected contour info.
    pub_world_map
        Publisher for 3D point cloud map.
    """

    # ── Lifecycle ──────────────────────────────────────────────────

    def __init__(self, name):
        """Initialise the detector node with all pub/sub and subsystems.

        Arguments
        ---------
        name : str
            ROS node name (used as namespace prefix for topics).
        """
        super().__init__(name)

        self.logger = self.get_logger()
        self.clock = self.get_clock()
        self.start_time = self.clock.now()
        self.detector = Detector(
            detector_config=DetectorConfig(),
            logger=self.logger,
            clock=self.clock,
            start_time=self.start_time,
        )

        self.pubraw = self.create_publisher(Image, name + '/raw', 3)
        self.pubann = self.create_publisher(
            Image, name + '/annotated', 3)
        self.pubseg = self.create_publisher(
            Image, name + '/segmentations', 3)

        self.pub_contours = self.create_publisher(
            ContourInfoArray, name + '/contour_info', 10)

        # ── Heartbeat ─────────────────────────────────────────────
        self.is_brain_online = False
        self.is_manipulator_online = False
        self.brain_last_seen = None
        self.manipulator_last_seen = None

        self.pub_heartbeat = self.create_publisher(
            Bool, name + '/heartbeat', 10)
        self.create_subscription(
            Bool, 'brain/heartbeat',
            self.recv_brain_heartbeat, 10)
        self.create_subscription(
            Bool, 'manipulator/heartbeat',
            self.recv_manipulator_heartbeat, 10)
        self.create_timer(1.0 / HEARTBEAT_RATE, self.heartbeat_tick)

        self.bridge = cv_bridge.CvBridge()

        # Queue size 1: only process the most recent frame
        self.sub = self.create_subscription(
            Image, '/image_raw', self.process_image_contours, 1
        )

        # ── 3D World Mapping ──────────────────────────────────────
        self.world_map = WorldMap(
            WorldMapConfig(), logger=self.logger)

        # Camera FK chain (4 DOFs: base, shoulder, elbow, wrist_tilt)
        self._camera_chain = KinematicChain(
            self, "world", "camera_optical_frame", CAMERA_JOINT_NAMES)

        # Scan sync buffers
        self._joint_history = deque()       # (stamp, q, qd)
        self._depth_history = deque()       # (stamp, xyzrgb)
        self._scan_count = 0

        self._ee_pointcloud = None
        self.create_subscription(
            PointCloud2, '/ee_cam/depth/points',
            self._recv_ee_pointcloud, 1)
        self.create_subscription(
            JointState, '/joint_states',
            self._recv_joint_states, 1)
        self.create_subscription(
            ScanRequestMsg, 'brain/worldmap_scan_request',
            self._recv_scan_request, 10)

        self.pub_world_map = self.create_publisher(
            PointCloud2, name + '/world_map', 1)

        # PointCloud caching (brain-triggered rebuild)
        self._cached_pointcloud_msg = None
        self._pointcloud_dirty = True
        if ENABLE_POINTCLOUD_CACHING:
            from std_msgs.msg import Bool as BoolMsg
            self.create_subscription(
                BoolMsg, 'brain/pointcloud_rebuild',
                self._recv_pointcloud_rebuild, 10)

        from visualization_msgs.msg import Marker
        self.pub_world_bounds = self.create_publisher(
            Marker, name + '/world_bounds', 1)

        # ── Worldmap Contour Detection ───────────────────────────
        self.pub_worldmap_markers = self.create_publisher(
            MarkerArray, name + '/worldmap_markers', 1)
        self.pub_worldmap_contours = self.create_publisher(
            ContourInfoArray, name + '/worldmap_contours', 10)
        self.create_subscription(
            WorldmapDetectRequestMsg, 'brain/worldmap_detect_request',
            self._recv_worldmap_detect_request, 10)

        # Latest-scan-only world map for single-scan detection mode.
        # Use confidence_threshold=-1 so single-observation voxels
        # (log_odds = log_odds_prior = 0) pass the query filter.
        latest_cfg = WorldMapConfig(confidence_threshold=-2.0)
        self._latest_scan_map = WorldMap(latest_cfg, logger=self.logger)

        # ── EE Camera ─────────────────────────────────────────────
        self._ee_color_frame = None
        if VISUAL_GRIP_CHECK or TEST_GRIPPER or ENABLE_CAMERA_FUSION:
            self.create_subscription(
                Image, '/ee_cam/color/image_raw',
                self._recv_ee_color, 1)

        # ── Visual Grip Check ─────────────────────────────────────
        if VISUAL_GRIP_CHECK or TEST_GRIPPER:
            self.create_subscription(
                GripCheckRequestMsg, 'brain/grip_check_request',
                self._recv_grip_check_request, 10)
            self.pub_grip_check_response = self.create_publisher(
                GripCheckResponseMsg,
                name + '/grip_check_response', 10)
            self.detector.init_depth_anything_model(
                DEPTH_ANYTHING_MODEL_ID, DEPTH_SERVER_URL)

        self.logger.info("Ball detector running...")

    def get_t(self):
        """Return elapsed seconds since node start."""
        now = self.get_clock().now()
        return (now - self.start_time).nanoseconds * 1e-9

    def shutdown(self):
        """Destroy the ROS node."""
        self.destroy_node()

    # ── Heartbeat Callbacks ───────────────────────────────────────

    def recv_brain_heartbeat(self, msg: Bool):
        """Handle brain heartbeat -- track online status."""
        was_online = self.is_brain_online
        self.is_brain_online = True
        self.brain_last_seen = self.get_t()
        self.logger.debug(
            f"[RECV brain/heartbeat] t={self.brain_last_seen:.4f}"
        )
        if not was_online:
            self.logger.info("Brain is now online")

    def recv_manipulator_heartbeat(self, msg: Bool):
        """Handle manipulator heartbeat -- track online status."""
        was_online = self.is_manipulator_online
        self.is_manipulator_online = True
        self.manipulator_last_seen = self.get_t()
        self.logger.debug(
            f"[RECV manipulator/heartbeat]"
            f" t={self.manipulator_last_seen:.4f}"
        )
        if not was_online:
            self.logger.info("Manipulator is now online")

    def heartbeat_tick(self):
        """Publish heartbeat and check for timed-out nodes."""
        t = self.get_t()

        self.pub_heartbeat.publish(Bool(data=True))
        self.logger.debug(f"[PUB detector/heartbeat] t={t:.4f}")

        if self.is_brain_online and self.brain_last_seen is not None:
            if t - self.brain_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Brain went offline")
                self.is_brain_online = False

        if (self.is_manipulator_online
                and self.manipulator_last_seen is not None):
            if t - self.manipulator_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Manipulator went offline")
                self.is_manipulator_online = False

    # ── Image Processing Callback ─────────────────────────────────

    def process_image_contours(self, msg: Image):
        """Handle incoming camera frame: detect, annotate, and publish.

        Arguments
        ---------
        msg : Image
            ROS Image message from the overhead camera.
        """
        self.logger.debug("[RECV /image_raw] frame processing started")
        raw_frame, raw_frame_hsv = self.detector.process_img_msg(msg)

        contour_infos, segmentations = (
            self.detector.perceive_from_image(raw_frame.copy(), raw_frame_hsv.copy())
        )

        if ENABLE_CAMERA_FUSION:
            self._run_camera_fusion(contour_infos)


        contour_msg = det_ros_bridge.build_contour_info_array(contour_infos, self.clock.now().to_msg())
        self.pub_contours.publish(contour_msg)
        self.logger.debug(
            f"[PUB detector/contour_info]"
            f" n_contours={len(contour_infos)}"
        )

        ann_frame = raw_frame.copy()
        for ci in contour_infos:
            self.detector.draw_annotated_shape_contour(ann_frame, ci)

        self.pubraw.publish(self.bridge.cv2_to_imgmsg(raw_frame, "rgb8"))
        self.pubann.publish(self.bridge.cv2_to_imgmsg(ann_frame, "rgb8"))
        self.pubseg.publish(self.bridge.cv2_to_imgmsg(segmentations, "rgb8"))

    # ── 3D World Mapping Callbacks ────────────────────────────────

    def process_worldmap_contours(self):
        """Run worldmap contour detection and publish results."""
        if not self.world_map.has_data:
            self.logger.info(
                "[worldmap_contours] No world map data, skipping")
            return

        level_results = self.detector.perceive_from_worldmap(
            self.world_map)

        all_contour_infos = []
        for _level, contour_infos in level_results:
            all_contour_infos.extend(contour_infos)

        self.logger.info(
            f"[worldmap_contours] Detected {len(all_contour_infos)}"
            f" blocks across {len(level_results)} levels")

        stamp = self.clock.now().to_msg()

        marker_array = det_ros_bridge.build_worldmap_marker_array(
            level_results, BLOCK_SIZE, stamp)
        self.pub_worldmap_markers.publish(marker_array)

        contour_msg = det_ros_bridge.build_contour_info_array(
            all_contour_infos, stamp)
        self.pub_worldmap_contours.publish(contour_msg)

    def _recv_worldmap_detect_request(self, msg: WorldmapDetectRequestMsg):
        """Handle brain request to run worldmap contour detection."""
        self.logger.info(
            f"[RECV brain/worldmap_detect_request] source={msg.source}")
        if msg.source == WorldmapDetectRequestMsg.SOURCE_LATEST_SCAN:
            self._process_latest_scan_contours()
        else:
            self.process_worldmap_contours()

    def _process_latest_scan_contours(self):
        """Run contour detection on only the latest EE depth scan."""
        # Build a fresh single-scan map from the latest depth/joint pair
        pair = self._find_best_scan_pair()
        if pair is None:
            self.logger.info(
                "[worldmap_contours/latest] No valid depth/joint pair")
            return

        xyzrgb, q, best_dt = pair
        q_cam = q[:4]
        self._camera_chain.fkin(q_cam)
        T_world_camera = T_from_Rp(self._camera_chain.tip_rot, self._camera_chain.tip_pos)

        self._latest_scan_map.reset()
        self._latest_scan_map.integrate(xyzrgb[:, :3], xyzrgb[:, 3:6], T_world_camera)

        if not self._latest_scan_map.has_data:
            self.logger.info(
                "[worldmap_contours] Latest scan map empty after integrate")
            return

        level_results = self.detector.perceive_from_worldmap(self._latest_scan_map)

        all_contour_infos = []
        for _level, contour_infos in level_results:
            all_contour_infos.extend(contour_infos)

        self.logger.info(
            f"[worldmap_contours/latest] Detected {len(all_contour_infos)}"
            f" blocks across {len(level_results)} levels")

        stamp = self.clock.now().to_msg()

        marker_array = det_ros_bridge.build_worldmap_marker_array(
            level_results, BLOCK_SIZE, stamp)
        self.pub_worldmap_markers.publish(marker_array)

        contour_msg = det_ros_bridge.build_contour_info_array(
            all_contour_infos, stamp)
        self.pub_worldmap_contours.publish(contour_msg)

    def _recv_joint_states(self, msg: JointState):
        """Buffer joint state for scan sync matching."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        q = np.array(msg.position)
        qd = np.array(msg.velocity)
        self._joint_history.append((stamp, q, qd))
        cutoff = stamp - JOINT_STATE_BUFFER_DURATION
        while self._joint_history and self._joint_history[0][0] < cutoff:
            self._joint_history.popleft()

    def _recv_ee_pointcloud(self, msg: PointCloud2):
        """Buffer end-effector point cloud for scan sync matching."""
        result = det_ros_bridge.process_ee_pointcloud(
            msg, self.logger)
        if result is None:
            return
        xyzrgb, stamp_msg = result
        self._ee_pointcloud = xyzrgb  # keep latest for grip check
        stamp = stamp_msg.stamp.sec + stamp_msg.stamp.nanosec * 1e-9
        self._depth_history.append((stamp, xyzrgb))
        cutoff = stamp - JOINT_STATE_BUFFER_DURATION
        while self._depth_history and self._depth_history[0][0] < cutoff:
            self._depth_history.popleft()

    def _recv_scan_request(self, msg: ScanRequestMsg):
        """Integrate the best-matching depth/joint pair into the world map.

        The brain's scan request acts as a trigger.  The detector searches
        its own depth and joint-state buffers for the freshest pair where
        the arm was stationary, computes the camera FK, and integrates.
        """
        pair = self._find_best_scan_pair()
        if pair is None:
            self.logger.debug(
                f"[scan {msg.request_id}] no valid depth/joint pair")
            return

        xyzrgb, q, best_dt = pair

        # Camera FK at matched joint state
        q_cam = q[:4]
        self._camera_chain.fkin(q_cam)
        T_world_camera = T_from_Rp(
            self._camera_chain.tip_rot, self._camera_chain.tip_pos)

        # Integrate
        self.world_map.integrate(
            xyzrgb[:, :3], xyzrgb[:, 3:6], T_world_camera)
        self._scan_count += 1
        self._pointcloud_dirty = True

        self.logger.debug(
            f"[scan {msg.request_id}] integrated (dt={best_dt:.3f}s)")

        if self.world_map.should_publish():
            self._publish_world_map()

    def _find_best_scan_pair(self):
        """Find the best (depth, joint) pair from buffered data.

        Iterates depth frames newest-first.  For each, finds the closest
        joint state and applies velocity + cooldown gates.  Returns the
        first valid match (freshest data that passed all gates), or None.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, float] or None
            (xyzrgb, q, dt) on success, None if no valid pair exists.
        """
        if not self._depth_history or not self._joint_history:
            return None

        dt_threshold = WorldMapConfig.scan_sync_dt_threshold
        vel_threshold = WorldMapConfig.scan_sync_velocity_threshold
        cooldown = WorldMapConfig.scan_sync_cooldown_samples

        for d_stamp, xyzrgb in reversed(self._depth_history):
            # Find closest joint state to this depth frame
            best_idx = None
            best_dt = float('inf')
            for i, (j_stamp, q, qd) in enumerate(self._joint_history):
                dt = abs(j_stamp - d_stamp)
                if dt < best_dt:
                    best_dt = dt
                    best_idx = i

            if best_idx is None or best_dt > dt_threshold:
                continue

            _, q, qd = self._joint_history[best_idx]

            # Velocity gate
            if qd is not None and np.linalg.norm(qd) > vel_threshold:
                continue

            # Cooldown gate
            start = max(0, best_idx - cooldown)
            cooldown_ok = True
            for i in range(start, best_idx):
                _, _, qd_prev = self._joint_history[i]
                if qd_prev is not None and np.linalg.norm(qd_prev) > vel_threshold:
                    cooldown_ok = False
                    break
            if not cooldown_ok:
                continue

            return (xyzrgb, q, best_dt)

        return None

    def _recv_pointcloud_rebuild(self, msg):
        """Mark PointCloud cache as dirty on brain rebuild signal."""
        self._pointcloud_dirty = True
        self.logger.debug("[RECV brain/pointcloud_rebuild]")

    # ── Publishing Helpers ────────────────────────────────────────

    def _publish_world_map(self):
        """Publish the accumulated 3D map as a PointCloud2 message."""
        result = det_ros_bridge.build_world_map_msg(
            self.world_map, self.clock.now().to_msg(),
            ENABLE_POINTCLOUD_CACHING,
            self._pointcloud_dirty,
            self._cached_pointcloud_msg, self.logger)
        if result is not None:
            msg, self._cached_pointcloud_msg, self._pointcloud_dirty = result
            self.pub_world_map.publish(msg)
        self._publish_world_bounds()

    def _publish_world_bounds(self):
        """Publish workspace bounds as a wireframe Marker."""
        marker = det_ros_bridge.build_world_bounds_marker(
            self.world_map.config, self.clock.now().to_msg())
        self.pub_world_bounds.publish(marker)

    # ── Camera Fusion ─────────────────────────────────────────────

    def _run_camera_fusion(self, contour_infos):
        """Fill detected block rectangles into the voxel store."""
        from legobuilder.vision.profiling import TimingContext
        from legobuilder.vision.fusion import contours_to_pointcloud

        with TimingContext("camera_fusion", self.logger):
            pts, colors = contours_to_pointcloud(
                contour_infos,
                z_height=BLOCK_SIZE,
                voxel_resolution=self.world_map.config.voxel_resolution,
            )
            if len(pts) > 0:
                self.world_map.integrate_world_points(pts, colors)

        self.logger.debug(
            f"[FUSION] {len(pts)} overhead pts integrated")

    # ── Visual Grip Check Callbacks ───────────────────────────────

    def _recv_ee_color(self, msg: Image):
        """Cache the latest end-effector color camera frame."""
        self._ee_color_frame = self.bridge.imgmsg_to_cv2(
            msg, "rgb8")

    def _recv_grip_check_request(self, msg: GripCheckRequestMsg):
        """Run grip analysis and publish result."""
        response = grip_check_handler.handle_grip_check_request(
            msg.request_id, self._ee_color_frame,
            self.detector, self.clock.now().to_msg(),
            self.logger)
        self.pub_grip_check_response.publish(response)


def main(args=None):
    """Entry point for the detector node."""
    rclpy.init(args=args)
    node = DetectorNode('detector')
    rclpy.spin(node)
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

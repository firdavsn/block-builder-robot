"""Detector ROS node for camera-based block detection and 3D mapping.

Subscribes to the overhead camera image topic, runs the detection
pipeline (HSV filtering, contour extraction, shape classification),
and publishes detected contour info to the brain node.  Also manages
3D world mapping via depth camera point clouds and visual grip quality
checks via the external depth estimation server.
"""

import cv2
import numpy as np
from pydantic import BaseModel
from typing import Union
from collections import defaultdict

import rclpy
import cv_bridge

from rclpy.node         import Node
from sensor_msgs.msg    import Image, PointCloud2, PointField
from sensor_msgs_py      import point_cloud2 as pc2
from geometry_msgs.msg  import Point, Pose, Quaternion

from legobuilder.vision.detection import Detector, DetectorConfig
from legobuilder.vision.world_map import WorldMap
from legobuilder.config import (
    HEARTBEAT_RATE, HEARTBEAT_TIMEOUT, WorldMapConfig,
    VISUAL_GRIP_CHECK, DEPTH_ANYTHING_MODEL_ID,
    DEPTH_SERVER_URL, TEST_GRIPPER,
)
from legobuilder_interfaces.msg import (
    ContourInfoMsg, ContourInfoArray, ScanRequestMsg,
    GripCheckRequestMsg, GripCheckResponseMsg,
)
from legobuilder.schemas import (
    ContourInfo,
    CircleContourInfo,
    RectangleContourInfo,
    Object, ObjectType,
    Color
)
from std_msgs.msg import Header, Bool

from sklearn.cluster import DBSCAN


class DetectorNode(Node):
    """ROS 2 node wrapping the detection pipeline and 3D world map.

    Processes overhead camera images at frame rate, extracts block
    contours via the :class:`Detector` pipeline, and publishes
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

    red = (255, 0, 0)
    green = (0, 255, 0)
    blue = (0, 0, 255)
    yellow = (255, 255, 0)
    white = (255, 255, 255)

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
            start_time=self.start_time
        )

        self.pubraw = self.create_publisher(Image, name+'/raw', 3)
        self.pubann = self.create_publisher(
            Image, name+'/annotated', 3)
        # self.pubbin = self.create_publisher(Image, name+'/binary',    3)
        self.pubseg = self.create_publisher(
            Image, name+'/segmentations', 3)

        self.pub_contours = self.create_publisher(
            ContourInfoArray, name+'/contour_info', 10)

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
            Image, '/image_raw', self.process, 1)

        # ── 3D World Mapping ──────────────────────────────────────
        self.world_map = WorldMap(
            WorldMapConfig(), logger=self.logger)

        self._ee_pointcloud = None
        self.create_subscription(
            PointCloud2, '/ee_cam/depth/points',
            self._recv_ee_pointcloud, 1)

        self.create_subscription(
            ScanRequestMsg, 'brain/scan_request',
            self._recv_scan_request, 10)

        self.pub_world_map = self.create_publisher(
            PointCloud2, name + '/world_map', 1)
        from visualization_msgs.msg import Marker
        self.pub_world_bounds = self.create_publisher(
            Marker, name + '/world_bounds', 1)

        # ── Visual Grip Check ─────────────────────────────────────
        self._ee_color_frame = None
        if VISUAL_GRIP_CHECK or TEST_GRIPPER:
            self.create_subscription(
                Image, '/ee_cam/color/image_raw',
                self._recv_ee_color, 1)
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

    # ── Image Processing Callbacks ────────────────────────────────

    def process(self, msg):
        """Handle incoming camera frame: detect, annotate, and publish.

        Runs the full detection pipeline, publishes contour info to the
        brain, annotates the frame, and publishes raw/annotated/segmentation
        images for visualization.

        Arguments
        ---------
        msg : Image
            ROS Image message from the overhead camera.
        """
        self.logger.debug(
            "[RECV /image_raw] frame processing started")
        raw_frame, raw_frame_hsv = self.detector.process_img_msg(
            msg)

        frame, contour_infos, segmentations = (
            self.detector.perceive(msg))

        contour_msg = self._create_contour_info_msg(contour_infos)
        self.pub_contours.publish(contour_msg)
        self.logger.debug(
            f"[PUB detector/contour_info]"
            f" n_contours={len(contour_infos)}"
        )

        for ci in contour_infos:
            self.detector.draw_annotated_shape_contour(frame, ci)

        self.pubraw.publish(
            self.bridge.cv2_to_imgmsg(raw_frame, "rgb8"))
        self.logger.debug("[PUB detector/raw]")

        self.pubann.publish(
            self.bridge.cv2_to_imgmsg(frame, "rgb8"))
        self.logger.debug("[PUB detector/annotated]")

        # Also publish the binary (black/white) image.
        # binary = self.detector.filter_color(raw_frame_hsv, Color.ORANGE)
        # self.pubbin.publish(self.bridge.cv2_to_imgmsg(binary))

        self.pubseg.publish(
            self.bridge.cv2_to_imgmsg(segmentations, "rgb8"))
        self.logger.debug("[PUB detector/segmentations]")

    # ── Message Serialisation ─────────────────────────────────────

    def _create_contour_info_msg(
        self, contour_infos: list[ContourInfo]
    ) -> ContourInfoArray:
        """Serialise ContourInfo list to a ContourInfoArray ROS message.

        Arguments
        ---------
        contour_infos : list[ContourInfo]
            Detected contours from the current frame.

        Returns
        -------
        ContourInfoArray
            ROS message ready for publishing.
        """
        msg = ContourInfoArray()
        msg.header = Header()
        msg.header.stamp = self.clock.now().to_msg()
        msg.header.frame_id = 'world'

        for ci in contour_infos:
            contour_msg = ContourInfoMsg()
            contour_msg.timestamp = ci.t
            contour_msg.frame_idx = ci.frame_idx
            contour_msg.color = ci.color.value

            if ci.is_circle:
                contour_msg.shape_type = ContourInfoMsg.CIRCLE
                contour_msg.center_x = float(ci.center_xy[0])
                contour_msg.center_y = float(ci.center_xy[1])
                contour_msg.radius_px = ci.radius
            elif ci.is_rectangle:
                contour_msg.shape_type = ContourInfoMsg.RECTANGLE
                contour_msg.center_x = float(ci.center_xy[0])
                contour_msg.center_y = float(ci.center_xy[1])
                contour_msg.length_px = int(ci.length)
                contour_msg.width_px = int(ci.width)
                contour_msg.angle = (
                    float(ci.angle)
                    if ci.angle is not None else 0.0)
                if ci.quaternion is not None:
                    contour_msg.quaternion = Quaternion(
                        x=ci.quaternion[0],
                        y=ci.quaternion[1],
                        z=ci.quaternion[2],
                        w=ci.quaternion[3]
                    )
                if ci.corner_xys is not None:
                    contour_msg.corner_world_xs = [
                        float(c[0]) for c in ci.corner_xys]
                    contour_msg.corner_world_ys = [
                        float(c[1]) for c in ci.corner_xys]
            elif ci.is_square:
                contour_msg.shape_type = ContourInfoMsg.SQUARE
                contour_msg.center_x = float(ci.center_xy[0])
                contour_msg.center_y = float(ci.center_xy[1])
                contour_msg.length_px = int(ci.size)
                contour_msg.width_px = int(ci.size)
                contour_msg.angle = (
                    float(ci.angle)
                    if ci.angle is not None else 0.0)
                if ci.quaternion is not None:
                    contour_msg.quaternion = Quaternion(
                        x=ci.quaternion[0],
                        y=ci.quaternion[1],
                        z=ci.quaternion[2],
                        w=ci.quaternion[3]
                    )
                if ci.corner_xys is not None:
                    contour_msg.corner_world_xs = [
                        float(c[0]) for c in ci.corner_xys]
                    contour_msg.corner_world_ys = [
                        float(c[1]) for c in ci.corner_xys]

            msg.contours.append(contour_msg)
            # self.logger.info(f"Preparing contour info for {len(msg.contours)} contours")

        return msg

    # ── 3D World Mapping Callbacks ────────────────────────────────

    def _recv_ee_pointcloud(self, msg: PointCloud2):
        """Cache the latest end-effector point cloud as Nx6 XYZRGB."""
        xyz = pc2.read_points_numpy(
            msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if xyz.size == 0:
            return

        # RealSense packs RGB as a float32 viewed as uint32: 0x00RRGGBB
        rgb_packed = pc2.read_points_numpy(
            msg, field_names=('rgb',), skip_nans=True)
        rgb_uint32 = rgb_packed.view(np.uint32).reshape(-1)
        r = ((rgb_uint32 >> 16) & 0xFF).astype(np.float64)
        g = ((rgb_uint32 >> 8) & 0xFF).astype(np.float64)
        b = (rgb_uint32 & 0xFF).astype(np.float64)

        self._ee_pointcloud = np.column_stack((xyz, r, g, b))
        self.logger.debug(
            f"[RECV ee_pointcloud] {len(xyz)} points (XYZRGB)")

    def _recv_scan_request(self, msg: ScanRequestMsg):
        """Integrate cached depth frame into the world map.

        Uses the camera pose provided by the brain (computed via FK)
        to transform the point cloud into world frame before integration.

        Arguments
        ---------
        msg : ScanRequestMsg
            Contains request_id and camera_to_world 4x4 transform.
        """
        if self._ee_pointcloud is None:
            self.logger.warn(
                f"[RECV brain/scan_request] id={msg.request_id}"
                " -- no point cloud available, skipping"
            )
            return

        self.logger.debug(
            f"[RECV brain/scan_request] id={msg.request_id}"
            " -- integrating depth frame into world map..."
        )

        T_world_camera = np.array(
            msg.camera_to_world).reshape(4, 4)
        points = self._ee_pointcloud[:, :3]
        colors = self._ee_pointcloud[:, 3:6]
        self.world_map.integrate(points, colors, T_world_camera)

        if self.world_map.should_publish():
            self._publish_world_map()
        self.logger.debug(
            f"[RECV brain/scan_request] id={msg.request_id}"
            f" -- integrated frame {self.world_map.frame_count}"
        )

    # ── Publishing Helpers ────────────────────────────────────────

    def _publish_world_map(self):
        """Publish the accumulated 3D map as a PointCloud2 message."""
        if not self.world_map.has_data:
            return

        msg = self.world_map.to_pointcloud2_msg(
            stamp=self.clock.now().to_msg())
        if msg is not None:
            self.pub_world_map.publish(msg)
            self.logger.debug(
                f"[PUB detector/world_map] {msg.width} points"
            )

        self._publish_world_bounds()

    def _publish_world_bounds(self):
        """Publish workspace bounds as a wireframe annular cylinder Marker."""
        import math
        from visualization_msgs.msg import Marker
        from geometry_msgs.msg import Point
        from std_msgs.msg import ColorRGBA

        from legobuilder.config import INNER_RADIUS, OUTER_RADIUS
        cfg = self.world_map.config
        cx = float(cfg.workspace_base_xy[0])
        cy = float(cfg.workspace_base_xy[1])
        r_in = INNER_RADIUS
        r_out = OUTER_RADIUS
        z_lo = cfg.workspace_z_min
        z_hi = cfg.workspace_z_max

        m = Marker()
        m.header.frame_id = 'world'
        m.header.stamp = self.clock.now().to_msg()
        m.ns = 'world_bounds'
        m.id = 0
        m.type = Marker.LINE_LIST
        m.action = Marker.ADD
        m.scale.x = 0.01
        m.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.6)
        m.pose.orientation.w = 1.0

        n_seg = 128

        def arc_pts(radius, z):
            """Return arc points clipped to x>0, y>0."""
            pts = []
            for i in range(n_seg):
                angle = 2.0 * math.pi * i / n_seg
                x = cx + radius * math.cos(angle)
                y = cy + radius * math.sin(angle)
                if x > 0.0 and y > 0.0:
                    pts.append(Point(x=x, y=y, z=z))
            return pts

        for radius in (r_in, r_out):
            for z in (z_lo, z_hi):
                pts = arc_pts(radius, z)
                for i in range(len(pts) - 1):
                    m.points.append(pts[i])
                    m.points.append(pts[i + 1])

        n_vert = 24
        for i in range(n_vert):
            angle = 2.0 * math.pi * i / n_vert
            for radius in (r_in, r_out):
                x = cx + radius * math.cos(angle)
                y = cy + radius * math.sin(angle)
                if x > 0.0 and y > 0.0:
                    m.points.append(
                        Point(x=x, y=y, z=z_lo))
                    m.points.append(
                        Point(x=x, y=y, z=z_hi))

        self.pub_world_bounds.publish(m)

    # ── Visual Grip Check Callbacks ───────────────────────────────

    def _recv_ee_color(self, msg: Image):
        """Cache the latest end-effector color camera frame."""
        self._ee_color_frame = self.bridge.imgmsg_to_cv2(
            msg, "rgb8")

    def _recv_grip_check_request(self, msg: GripCheckRequestMsg):
        """Run depth estimation and grip analysis, publish result.

        Arguments
        ---------
        msg : GripCheckRequestMsg
            Contains request_id for correlation.
        """
        from legobuilder.vision.grip_analyzer import GripQuality

        request_id = msg.request_id
        self.logger.info(
            f"[RECV brain/grip_check_request] id={request_id}")

        response = GripCheckResponseMsg()
        response.header.stamp = self.clock.now().to_msg()
        response.request_id = request_id

        if self._ee_color_frame is None:
            self.logger.warn(
                "No EE color frame available for grip check")
            response.grip_quality = (
                GripCheckResponseMsg.GRIP_NO_FRAME)
            self.pub_grip_check_response.publish(response)
            return

        result, depth_map = self.detector.analyze_grip(
            self._ee_color_frame, request_id=request_id)

        response.grip_quality = int(result.quality)
        response.diagonal_score = result.diagonal_score
        response.height_score = result.height_score
        self.pub_grip_check_response.publish(response)

        self.logger.info(
            f"[PUB detector/grip_check_response]"
            f" id={request_id}"
            f" quality={result.quality.name}"
            f" diag={result.diagonal_score:.2f}"
            f" height={result.height_score:.2f}"
        )

        # if TEST_GRIPPER and depth_map is not None:
        #     self._show_grip_debug(depth_map, result)

    # ── Debug Helpers ─────────────────────────────────────────────

    def _show_grip_debug(self, depth_map, result):
        """Show depth map with trapezoid overlays for grip debugging."""
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from legobuilder.config import (
            GRIP_TOP_FINGER_TRAP, GRIP_BLOCK_TRAP,
            GRIP_BOTTOM_FINGER_TRAP,
            GRIP_IMAGE_CROP_X, GRIP_COLUMN_STD_THRESHOLD,
            GRIP_HIGH_THRESHOLD,
        )

        h, w = depth_map.shape
        crop = GRIP_IMAGE_CROP_X
        scale = 1.0 - crop

        def to_cropped_pixels(trap):
            """Convert normalised trap coords to cropped pixels."""
            return [
                ((x - crop) / scale * w, y * h)
                for x, y in trap]

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.imshow(depth_map, cmap='gray')

        for trap, color in [
            (GRIP_TOP_FINGER_TRAP, 'blue'),
            (GRIP_BLOCK_TRAP, 'green'),
            (GRIP_BOTTOM_FINGER_TRAP, 'blue'),
        ]:
            pts = to_cropped_pixels(trap)
            poly = patches.Polygon(
                pts, closed=True, facecolor=color,
                alpha=0.25, edgecolor=color, linewidth=1.5)
            ax.add_patch(poly)

        block_adj = [
            ((x - crop) / scale, y)
            for x, y in GRIP_BLOCK_TRAP]
        block_xs = [x for x, y in block_adj]
        x_min, x_max = min(block_xs), max(block_xs)
        x_span = x_max - x_min
        col_positions = np.linspace(
            x_min - x_span * 0.5, x_max, 10)

        tl, tr, br, bl = block_adj
        for i, cx_pos in enumerate(col_positions):
            dx_top = tr[0] - tl[0]
            t_top = ((cx_pos - tl[0]) / dx_top
                     if abs(dx_top) > 1e-9 else 0.5)
            y_top = (tl[1]
                     + np.clip(t_top, 0, 1) * (tr[1] - tl[1]))
            dx_bot = br[0] - bl[0]
            t_bot = ((cx_pos - bl[0]) / dx_bot
                     if abs(dx_bot) > 1e-9 else 0.5)
            y_bot = (bl[1]
                     + np.clip(t_bot, 0, 1) * (br[1] - bl[1]))

            px = cx_pos * w
            py_top, py_bot = y_top * h, y_bot * h

            if i < len(result.column_stds):
                col_color = (
                    'red'
                    if result.column_stds[i]
                    > GRIP_COLUMN_STD_THRESHOLD
                    else 'lime')
                label = f'{result.column_stds[i]:.1f}'
            else:
                col_color, label = 'yellow', '?'
            ax.plot(
                [px, px], [py_top, py_bot],
                color=col_color, linewidth=2)
            ax.text(
                px, py_top - 5, label,
                ha='center', va='bottom',
                fontsize=7, color=col_color,
                fontweight='bold')

        stds_str = ', '.join(
            f'{s:.1f}' for s in result.column_stds)
        title = (
            f"Quality: {result.quality.name}  |  "
            f"High cols: {result.n_high_columns}/10\n"
            f"Col stds: [{stds_str}]"
            f"  (thresh={GRIP_COLUMN_STD_THRESHOLD})\n"
            f"Height: {result.height_score:.2f}"
            f"  (high_thresh={GRIP_HIGH_THRESHOLD})"
        )
        ax.set_title(
            title, fontsize=10, fontfamily='monospace')
        ax.set_axis_off()
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)


def main(args=None):
    """Entry point for the detector node."""
    rclpy.init(args=args)
    node = DetectorNode('detector')
    rclpy.spin(node)
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

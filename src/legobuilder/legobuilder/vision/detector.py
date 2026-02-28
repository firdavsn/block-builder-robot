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
from legobuilder.config import HEARTBEAT_RATE, HEARTBEAT_TIMEOUT, WorldMapConfig, VISUAL_GRIP_CHECK, DEPTH_ANYTHING_MODEL_ID, DEPTH_SERVER_URL, TEST_GRIPPER
from legobuilder_interfaces.msg import ContourInfoMsg, ContourInfoArray, ScanRequestMsg, GripCheckRequestMsg, GripCheckResponseMsg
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
    # Pick some colors, assuming RGB8 encoding.
    red    = (255,   0,   0)
    green  = (  0, 255,   0)
    blue   = (  0,   0, 255)
    yellow = (255, 255,   0)
    white  = (255, 255, 255)

    # Initialization.
    def __init__(self, name):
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

        ### Publishers ###
        self.pubraw = self.create_publisher(Image, name+'/raw',       3)
        self.pubann = self.create_publisher(Image, name+'/annotated', 3)
        # self.pubbin = self.create_publisher(Image, name+'/binary',    3)
        self.pubseg = self.create_publisher(Image, name+'/segmentations', 3)

        # Create a publisher to send raw contour info to brain
        self.pub_contours = self.create_publisher(ContourInfoArray, name+'/contour_info', 10)

        # Heartbeat system
        self.is_brain_online = False
        self.is_manipulator_online = False
        self.brain_last_seen = None
        self.manipulator_last_seen = None

        self.pub_heartbeat = self.create_publisher(Bool, name + '/heartbeat', 10)
        self.create_subscription(Bool, 'brain/heartbeat', self.recv_brain_heartbeat, 10)
        self.create_subscription(Bool, 'manipulator/heartbeat', self.recv_manipulator_heartbeat, 10)
        self.create_timer(1.0 / HEARTBEAT_RATE, self.heartbeat_tick)

        # Set up the OpenCV bridge.
        self.bridge = cv_bridge.CvBridge()

        # Finally, subscribe to the incoming image topic.  Using a
        # queue size of one means only the most recent message is
        # stored for the next subscriber callback.
        self.sub = self.create_subscription(
            Image, '/image_raw', self.process, 1)

        # ── 3D World Mapping ──────────────────────────────────────────
        self.world_map = WorldMap(WorldMapConfig(), logger=self.logger)

        # End-effector depth camera subscriber (cache latest point cloud)
        self._ee_pointcloud = None
        self.create_subscription(
            PointCloud2, '/ee_cam/depth/points', self._recv_ee_pointcloud, 1)

        # Scan request from brain (contains camera pose)
        self.create_subscription(
            ScanRequestMsg, 'brain/scan_request', self._recv_scan_request, 10)

        # Publish accumulated 3D map
        self.pub_world_map = self.create_publisher(PointCloud2, name + '/world_map', 1)
        from visualization_msgs.msg import Marker
        self.pub_world_bounds = self.create_publisher(Marker, name + '/world_bounds', 1)

        # ── Visual Grip Check ───────────────────────────────────────────
        self._ee_color_frame = None
        if VISUAL_GRIP_CHECK or TEST_GRIPPER:
            self.create_subscription(
                Image, '/ee_cam/color/image_raw', self._recv_ee_color, 1)
            self.create_subscription(
                GripCheckRequestMsg, 'brain/grip_check_request',
                self._recv_grip_check_request, 10)
            self.pub_grip_check_response = self.create_publisher(
                GripCheckResponseMsg, name + '/grip_check_response', 10)
            self.detector.init_depth_anything_model(DEPTH_ANYTHING_MODEL_ID, DEPTH_SERVER_URL)

        # Report.
        self.logger.info("Ball detector running...")
        
    def get_t(self):
        now = self.get_clock().now()
        return (now - self.start_time).nanoseconds * 1e-9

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

    def recv_manipulator_heartbeat(self, msg: Bool):
        """Callback for manipulator heartbeat."""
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

        # Publish our heartbeat
        self.pub_heartbeat.publish(Bool(data=True))
        self.logger.debug(f"[PUB detector/heartbeat] t={t:.4f}")

        # Check for timed-out nodes
        if self.is_brain_online and self.brain_last_seen is not None:
            if t - self.brain_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Brain went offline")
                self.is_brain_online = False

        if self.is_manipulator_online and self.manipulator_last_seen is not None:
            if t - self.manipulator_last_seen > HEARTBEAT_TIMEOUT:
                self.logger.warn("Manipulator went offline")
                self.is_manipulator_online = False

    # Shutdown
    def shutdown(self):
        # No particular cleanup, just shut down the node.
        self.destroy_node()

    def _create_contour_info_msg(self, contour_infos: list[ContourInfo]) -> ContourInfoArray:
        """Convert ContourInfo list to ContourInfoArray message."""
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
                contour_msg.angle = float(ci.angle) if ci.angle is not None else 0.0
                if ci.quaternion is not None:
                    contour_msg.quaternion = Quaternion(
                        x=ci.quaternion[0],
                        y=ci.quaternion[1],
                        z=ci.quaternion[2],
                        w=ci.quaternion[3]
                    )
                if ci.corner_xys is not None:
                    contour_msg.corner_world_xs = [float(c[0]) for c in ci.corner_xys]
                    contour_msg.corner_world_ys = [float(c[1]) for c in ci.corner_xys]
            elif ci.is_square:
                contour_msg.shape_type = ContourInfoMsg.SQUARE
                contour_msg.center_x = float(ci.center_xy[0])
                contour_msg.center_y = float(ci.center_xy[1])
                contour_msg.length_px = int(ci.size)
                contour_msg.width_px = int(ci.size)
                contour_msg.angle = float(ci.angle) if ci.angle is not None else 0.0
                if ci.quaternion is not None:
                    contour_msg.quaternion = Quaternion(
                        x=ci.quaternion[0],
                        y=ci.quaternion[1],
                        z=ci.quaternion[2],
                        w=ci.quaternion[3]
                    )
                if ci.corner_xys is not None:
                    contour_msg.corner_world_xs = [float(c[0]) for c in ci.corner_xys]
                    contour_msg.corner_world_ys = [float(c[1]) for c in ci.corner_xys]

            msg.contours.append(contour_msg)
            
            # self.logger.info(f"Preparing contour info for {len(msg.contours)} contours")

        return msg

    # Process the image (detect the ball).
    def process(self, msg):
        self.logger.debug("[RECV /image_raw] frame processing started")
        raw_frame, raw_frame_hsv = self.detector.process_img_msg(msg)
        
        # Perceive objects (no buffering/clustering/detection)
        frame, contour_infos, segmentations = self.detector.perceive(msg)

        # Publish raw contour info to brain
        contour_msg = self._create_contour_info_msg(contour_infos)
        self.pub_contours.publish(contour_msg)
        self.logger.debug(
            f"[PUB detector/contour_info]"
            f" n_contours={len(contour_infos)}"
        )

        # Draw annotations on frame
        for ci in contour_infos:
            self.detector.draw_annotated_shape_contour(frame, ci)

        # Publish raw (unprocessed) image
        self.pubraw.publish(self.bridge.cv2_to_imgmsg(raw_frame, "rgb8"))
        self.logger.debug("[PUB detector/raw]")

        # Convert the frame back into a ROS image and republish.
        self.pubann.publish(self.bridge.cv2_to_imgmsg(frame, "rgb8"))
        self.logger.debug("[PUB detector/annotated]")

        # Also publish the binary (black/white) image.
        # binary = self.detector.filter_color(raw_frame_hsv, Color.ORANGE)
        # self.pubbin.publish(self.bridge.cv2_to_imgmsg(binary))
        
        # Publish the segmentations image.
        self.pubseg.publish(self.bridge.cv2_to_imgmsg(segmentations, "rgb8"))
        self.logger.debug("[PUB detector/segmentations]")
        


    # ── 3D World Mapping Callbacks ──────────────────────────────────

    def _recv_ee_pointcloud(self, msg: PointCloud2):
        """Cache the latest end-effector point cloud as an Nx6 (XYZRGB) numpy array."""
        xyz = pc2.read_points_numpy(msg, field_names=('x', 'y', 'z'),
                                    skip_nans=True)
        if xyz.size == 0:
            return

        # Extract packed RGB field and unpack into separate R, G, B columns.
        # RealSense PointCloud2 stores color as a float32 that is actually a
        # bit-packed uint32: 0x00RRGGBB.
        rgb_packed = pc2.read_points_numpy(msg, field_names=('rgb',),
                                           skip_nans=True)
        rgb_uint32 = rgb_packed.view(np.uint32).reshape(-1)
        r = ((rgb_uint32 >> 16) & 0xFF).astype(np.float64)
        g = ((rgb_uint32 >> 8) & 0xFF).astype(np.float64)
        b = (rgb_uint32 & 0xFF).astype(np.float64)

        self._ee_pointcloud = np.column_stack((xyz, r, g, b))
        self.logger.debug(f"[RECV ee_pointcloud] {len(xyz)} points (XYZRGB)")

    def _recv_scan_request(self, msg: ScanRequestMsg):
        """
        Handle a scan request from the brain.

        Integrates the latest cached depth frame into the world map
        using the camera pose provided by the brain (computed via FK).
        """
        if self._ee_pointcloud is None:
            self.logger.warn(
                f"[RECV brain/scan_request] id={msg.request_id} — "
                "no point cloud available, skipping"
            )
            return
        
        self.logger.debug(
            f"[RECV brain/scan_request] id={msg.request_id} — "
            "integrating depth frame into world map..."
        )

        T_world_camera = np.array(msg.camera_to_world).reshape(4, 4)
        points = self._ee_pointcloud[:, :3]
        colors = self._ee_pointcloud[:, 3:6]
        self.world_map.integrate(points, colors, T_world_camera)

        if self.world_map.should_publish():
            self._publish_world_map()
        self.logger.debug(
            f"[RECV brain/scan_request] id={msg.request_id} — "
            f"integrated frame {self.world_map.frame_count}"
        )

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
        """Publish workspace bounds as a red wireframe annular cylinder Marker."""
        import math
        from visualization_msgs.msg import Marker
        from geometry_msgs.msg import Point
        from std_msgs.msg import ColorRGBA

        from legobuilder.config import INNER_RADIUS, OUTER_RADIUS
        cfg = self.world_map.config
        cx, cy = float(cfg.workspace_base_xy[0]), float(cfg.workspace_base_xy[1])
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
        m.scale.x = 0.01  # line width in meters
        m.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.6)
        m.pose.orientation.w = 1.0

        # Generate arc points, clipped to x>0 and y>0 (matches is_point_reachable)
        n_seg = 128
        def arc_pts(radius, z):
            """Return points on the arc where x>0 and y>0."""
            pts = []
            for i in range(n_seg):
                angle = 2.0 * math.pi * i / n_seg
                x = cx + radius * math.cos(angle)
                y = cy + radius * math.sin(angle)
                if x > 0.0 and y > 0.0:
                    pts.append(Point(x=x, y=y, z=z))
            return pts

        # 4 arcs: inner/outer at z_lo/z_hi
        for radius in (r_in, r_out):
            for z in (z_lo, z_hi):
                pts = arc_pts(radius, z)
                for i in range(len(pts) - 1):
                    m.points.append(pts[i])
                    m.points.append(pts[i + 1])

        # Vertical lines connecting top/bottom at regular intervals
        n_vert = 24
        for i in range(n_vert):
            angle = 2.0 * math.pi * i / n_vert
            for radius in (r_in, r_out):
                x = cx + radius * math.cos(angle)
                y = cy + radius * math.sin(angle)
                if x > 0.0 and y > 0.0:
                    m.points.append(Point(x=x, y=y, z=z_lo))
                    m.points.append(Point(x=x, y=y, z=z_hi))

        self.pub_world_bounds.publish(m)

    # ── Visual Grip Check Callbacks ─────────────────────────────────

    def _recv_ee_color(self, msg: Image):
        """Cache the latest EE color camera frame."""
        self._ee_color_frame = self.bridge.imgmsg_to_cv2(msg, "rgb8")

    def _recv_grip_check_request(self, msg: GripCheckRequestMsg):
        """Handle grip check request: run depth estimation and analyze grip quality."""
        from legobuilder.vision.grip_analyzer import GripQuality

        request_id = msg.request_id
        self.logger.info(f"[RECV brain/grip_check_request] id={request_id}")

        response = GripCheckResponseMsg()
        response.header.stamp = self.clock.now().to_msg()
        response.request_id = request_id

        if self._ee_color_frame is None:
            self.logger.warn("No EE color frame available for grip check")
            response.grip_quality = GripCheckResponseMsg.GRIP_NO_FRAME
            self.pub_grip_check_response.publish(response)
            return

        result, depth_map = self.detector.analyze_grip(
            self._ee_color_frame, request_id=request_id)

        response.grip_quality = int(result.quality)
        response.diagonal_score = result.diagonal_score
        response.height_score = result.height_score
        self.pub_grip_check_response.publish(response)

        self.logger.info(
            f"[PUB detector/grip_check_response] id={request_id} "
            f"quality={result.quality.name} "
            f"diag={result.diagonal_score:.2f} height={result.height_score:.2f}"
        )

        # if TEST_GRIPPER and depth_map is not None:
        #     self._show_grip_debug(depth_map, result)

    def _show_grip_debug(self, depth_map, result):
        """Show cropped depth map with trapezoid overlays and column samples."""
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from legobuilder.config import (
            GRIP_TOP_FINGER_TRAP, GRIP_BLOCK_TRAP, GRIP_BOTTOM_FINGER_TRAP,
            GRIP_IMAGE_CROP_X, GRIP_COLUMN_STD_THRESHOLD, GRIP_HIGH_THRESHOLD,
        )

        h, w = depth_map.shape
        crop = GRIP_IMAGE_CROP_X
        scale = 1.0 - crop

        def to_cropped_pixels(trap):
            return [((x - crop) / scale * w, y * h) for x, y in trap]

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.imshow(depth_map, cmap='gray')

        # Draw trapezoid regions
        for trap, color in [
            (GRIP_TOP_FINGER_TRAP, 'blue'),
            (GRIP_BLOCK_TRAP, 'green'),
            (GRIP_BOTTOM_FINGER_TRAP, 'blue'),
        ]:
            pts = to_cropped_pixels(trap)
            poly = patches.Polygon(pts, closed=True, facecolor=color, alpha=0.25,
                                   edgecolor=color, linewidth=1.5)
            ax.add_patch(poly)

        # Draw 10 sample columns (extending left of block trapezoid)
        block_adj = [((x - crop) / scale, y) for x, y in GRIP_BLOCK_TRAP]
        block_xs = [x for x, y in block_adj]
        x_min, x_max = min(block_xs), max(block_xs)
        x_span = x_max - x_min
        col_positions = np.linspace(x_min - x_span * 0.5, x_max, 10)

        tl, tr, br, bl = block_adj
        for i, cx in enumerate(col_positions):
            dx_top = tr[0] - tl[0]
            t_top = (cx - tl[0]) / dx_top if abs(dx_top) > 1e-9 else 0.5
            y_top = tl[1] + np.clip(t_top, 0, 1) * (tr[1] - tl[1])
            dx_bot = br[0] - bl[0]
            t_bot = (cx - bl[0]) / dx_bot if abs(dx_bot) > 1e-9 else 0.5
            y_bot = bl[1] + np.clip(t_bot, 0, 1) * (br[1] - bl[1])

            px = cx * w
            py_top, py_bot = y_top * h, y_bot * h

            if i < len(result.column_stds):
                col_color = 'red' if result.column_stds[i] > GRIP_COLUMN_STD_THRESHOLD else 'lime'
                label = f'{result.column_stds[i]:.1f}'
            else:
                col_color, label = 'yellow', '?'
            ax.plot([px, px], [py_top, py_bot], color=col_color, linewidth=2)
            ax.text(px, py_top - 5, label, ha='center', va='bottom',
                    fontsize=7, color=col_color, fontweight='bold')

        stds_str = ', '.join(f'{s:.1f}' for s in result.column_stds)
        title = (
            f"Quality: {result.quality.name}  |  "
            f"High cols: {result.n_high_columns}/10\n"
            f"Col stds: [{stds_str}]  (thresh={GRIP_COLUMN_STD_THRESHOLD})\n"
            f"Height: {result.height_score:.2f}  (high_thresh={GRIP_HIGH_THRESHOLD})"
        )
        ax.set_title(title, fontsize=10, fontfamily='monospace')
        ax.set_axis_off()
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode('detector')
    rclpy.spin(node)
    node.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()

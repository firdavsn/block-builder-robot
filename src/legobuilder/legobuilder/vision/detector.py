import cv2
import numpy as np
from pydantic import BaseModel
from typing import Union
from collections import defaultdict

import rclpy
import cv_bridge

from rclpy.node         import Node
from sensor_msgs.msg    import Image, CameraInfo, PointCloud2, PointField
from geometry_msgs.msg  import Point, Pose, Quaternion

from legobuilder.vision.detection import Detector, DetectorConfig
from legobuilder.vision.world_map import WorldMap
from legobuilder.config import HEARTBEAT_RATE, HEARTBEAT_TIMEOUT, WorldMapConfig
from legobuilder_interfaces.msg import ContourInfoMsg, ContourInfoArray, ScanRequestMsg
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
        # self.world_map = WorldMap(WorldMapConfig(), logger=self.logger)

        # # End-effector depth camera subscribers (cache latest frames)
        # self._ee_depth = None
        # self._ee_color = None
        # self._ee_camera_info_received = False
        # self.create_subscription(
        #     Image, '/ee_cam/depth/image_raw', self._recv_ee_depth, 1)
        # self.create_subscription(
        #     Image, '/ee_cam/color/image_raw', self._recv_ee_color, 1)
        # self.create_subscription(
        #     CameraInfo, '/ee_cam/depth/camera_info', self._recv_ee_camera_info, 1)

        # # Scan request from brain (contains camera pose)
        # self.create_subscription(
        #     ScanRequestMsg, 'brain/scan_request', self._recv_scan_request, 10)

        # # Publish accumulated 3D map
        # self.pub_world_map = self.create_publisher(PointCloud2, name + '/world_map', 1)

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

            msg.contours.append(contour_msg)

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

    def _recv_ee_depth(self, msg: Image):
        """Cache the latest end-effector depth image."""
        self._ee_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    def _recv_ee_color(self, msg: Image):
        """Cache the latest end-effector color image."""
        self._ee_color = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')

    def _recv_ee_camera_info(self, msg: CameraInfo):
        """Update WorldMap intrinsics from CameraInfo (called once)."""
        if not self._ee_camera_info_received:
            self.world_map.update_intrinsics_from_camera_info(msg)
            self._ee_camera_info_received = True

    def _recv_scan_request(self, msg: ScanRequestMsg):
        """
        Handle a scan request from the brain.

        Integrates the latest cached depth frame into the world map
        using the camera pose provided by the brain (computed via FK).
        """
        if self._ee_depth is None:
            self.logger.warn(
                f"[RECV brain/scan_request] id={msg.request_id} — "
                "no depth image available, skipping"
            )
            return

        self.logger.info(
            f"[RECV brain/scan_request] id={msg.request_id} — "
            "integrating depth frame into world map"
        )
        
        T_world_camera = np.array(msg.camera_to_world).reshape(4, 4)
        self.world_map.integrate(
            self._ee_depth, T_world_camera, color_image=self._ee_color
        )

        self._publish_world_map()
        self.logger.info(
            f"[RECV brain/scan_request] id={msg.request_id} — "
            f"integrated frame {self.world_map.frame_count}"
        )

    def _publish_world_map(self):
        """Publish the accumulated 3D map as a PointCloud2 message."""
        if not self.world_map.has_data:
            return

        points = self.world_map.get_numpy_points(remove_outliers=True)
        if len(points) == 0:
            return

        msg = PointCloud2()
        msg.header.stamp = self.clock.now().to_msg()
        msg.header.frame_id = 'world'
        msg.height = 1
        msg.width = len(points)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12  # 3 * float32
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        msg.data = points.astype(np.float32).tobytes()

        self.pub_world_map.publish(msg)
        self.logger.debug(
            f"[PUB detector/world_map] {len(points)} points"
        )


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode('detector')
    rclpy.spin(node)
    node.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()

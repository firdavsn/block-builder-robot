import cv2
import numpy as np
from pydantic import BaseModel
from typing import Union
from collections import defaultdict

import rclpy
import cv_bridge

from rclpy.node         import Node
from sensor_msgs.msg    import Image
from geometry_msgs.msg  import Point, Pose, Quaternion

from legobuilder.vision.detection import Detector, DetectorConfig
from legobuilder.config import HEARTBEAT_RATE, HEARTBEAT_TIMEOUT
from legobuilder_interfaces.msg import ContourInfoMsg, ContourInfoArray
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
        if not was_online:
            self.logger.info("Brain is now online")

    def recv_manipulator_heartbeat(self, msg: Bool):
        """Callback for manipulator heartbeat."""
        was_online = self.is_manipulator_online
        self.is_manipulator_online = True
        self.manipulator_last_seen = self.get_t()
        if not was_online:
            self.logger.info("Manipulator is now online")

    def heartbeat_tick(self):
        """Publish heartbeat and check for timed-out nodes."""
        t = self.get_t()

        # Publish our heartbeat
        self.pub_heartbeat.publish(Bool(data=True))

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
        raw_frame, raw_frame_hsv = self.detector.process_img_msg(msg)
        
        # Perceive objects (no buffering/clustering/detection)
        frame, contour_infos, segmentations = self.detector.perceive(msg)

        # Publish raw contour info to brain
        contour_msg = self._create_contour_info_msg(contour_infos)
        self.pub_contours.publish(contour_msg)
        # self.logger.info(f"Published {len(contour_infos)} contour infos")

        # Draw annotations on frame
        for ci in contour_infos:
            self.detector.draw_annotated_shape_contour(frame, ci)

        # Publish raw (unprocessed) image
        self.pubraw.publish(self.bridge.cv2_to_imgmsg(raw_frame, "rgb8"))

        # Convert the frame back into a ROS image and republish.
        self.pubann.publish(self.bridge.cv2_to_imgmsg(frame, "rgb8"))

        # Also publish the binary (black/white) image.
        # binary = self.detector.filter_color(raw_frame_hsv, Color.ORANGE)
        # self.pubbin.publish(self.bridge.cv2_to_imgmsg(binary))
        
        # Publish the segmentations image.
        self.pubseg.publish(self.bridge.cv2_to_imgmsg(segmentations, "rgb8"))
        


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode('detector')
    rclpy.spin(node)
    node.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()

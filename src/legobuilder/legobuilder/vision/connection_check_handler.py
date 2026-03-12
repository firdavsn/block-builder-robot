"""Connection check handler for the Detector node.

Performs a one-shot connection detection on the current overhead frame
and returns a response message with the count of blocks near the
connection detection position.
"""

import numpy as np

from legobuilder_interfaces.msg import ConnectionCheckResponseMsg

from legobuilder.config import (
    CONNECTION_DETECTION_POS,
    CONNECTION_DETECTION_RADIUS,
)


def handle_connection_check_request(
    request_id, detector, overhead_frame_rgb, overhead_frame_hsv,
    stamp, logger,
):
    """Run connection detection on current overhead frame, return response.

    Arguments
    ---------
    request_id : str
        Correlation ID from the connection check request.
    detector : Detector
        Core detection pipeline instance.
    overhead_frame_rgb : np.ndarray or None
        Cached overhead camera frame (RGB uint8).
    overhead_frame_hsv : np.ndarray or None
        Cached overhead camera frame (HSV uint8).
    stamp
        A ROS builtin_interfaces/Time message for the header.
    logger
        ROS logger for debug output.

    Returns
    -------
    ConnectionCheckResponseMsg
        Populated response message ready for publishing.
    """
    logger.info(
        f"[RECV brain/connection_check_request] id={request_id}")

    response = ConnectionCheckResponseMsg()
    response.header.stamp = stamp
    response.request_id = request_id

    if overhead_frame_rgb is None or overhead_frame_hsv is None:
        logger.warn(
            "No overhead frame available for connection check")
        response.nearby_count = 0
        return response

    contour_infos, _seg = detector.perceive_from_image(
        overhead_frame_rgb.copy(),
        overhead_frame_hsv.copy(),
        connection_detection=True,
    )

    # Count square contours within radius of the detection position
    nearby_count = 0
    for ci in contour_infos:
        if not hasattr(ci, 'center_xy'):
            continue
        dx = ci.center_xy[0] - CONNECTION_DETECTION_POS[0]
        dy = ci.center_xy[1] - CONNECTION_DETECTION_POS[1]
        if (dx * dx + dy * dy) <= CONNECTION_DETECTION_RADIUS ** 2:
            nearby_count += 1

    response.nearby_count = nearby_count

    logger.info(
        f"[PUB detector/connection_check_response]"
        f" id={request_id}"
        f" nearby_count={nearby_count}"
    )

    return response

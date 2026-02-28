"""Core detection pipeline for block recognition.

Processes overhead camera images through a multi-stage pipeline:
HSV color filtering, morphological cleanup, contour extraction and
shape classification (circle, rectangle, square), pixel-to-world
coordinate mapping, and per-color segmentation overlay.
"""

import numpy as np
from numpy import ndarray as arr
import cv2
import cv_bridge

from pydantic import BaseModel
from collections import defaultdict

from legobuilder.schemas import (
    ContourInfo,
    CircleContourInfo,
    RectangleContourInfo,
    SquareContourInfo,
    ObjectType, Object, Color
)
from legobuilder.vision.mapping import Mapper
from sklearn.cluster import DBSCAN


from legobuilder.config import (
    USE_MULTIPLE_PERSPECTIVES,
    ARUCO_SETTINGS,
    PIXEL_TO_WORLD_OFFSET,
    HSV_LIMITS,
    ERODE_DILATE_ITERATIONS,
    CIRCLE_CONTOUR_TOLERANCE,
    RECTANGLE_CONTOUR_TOLERANCE,
    SQUARE_CONTOUR_TOLERANCE,
    SQUARE_LENGTH_THRESH,
    CLUSTERING_SETTINGS,
    PRESENCE_DURATION_THRESHOLD,
    ABSENCE_DURATION_TOLERANCE,
    STABILITY_THRESHOLDS,
    SMOOTHING_WINDOW_DURATION,
    CALIBRATION_INTERVAL,
)


# ── Configuration ─────────────────────────────────────────────────────


class DetectorConfig(BaseModel):
    """Pydantic configuration model for the detection pipeline.

    Aggregates all tuneable parameters from config.py into a single
    validated object passed to the :class:`Detector` constructor.

    Attributes
    ----------
    use_multiple_perspectives : bool
        Whether to require all ArUco quadrants for calibration.
    aruco_settings : dict
        Per-quadrant ArUco marker configuration.
    pixel_to_world_offset : tuple[float, float]
        Additive (dx, dy) correction for coordinate mapping.
    calibration_interval : float
        Seconds between automatic recalibrations.
    hsv_limits : dict
        Per-color HSV range arrays keyed by :class:`Color`.
    erode_dilate_iterations : int
        Morphological open/close iteration count.
    circle_contour_tolerance : float
        Area-ratio tolerance for circle classification.
    rectangle_contour_tolerance : float
        Area-ratio tolerance for rectangle classification.
    square_contour_tolerance : float
        Aspect-ratio tolerance for square classification.
    square_length_threshold : float
        Minimum side length (world metres) for a valid square.
    clustering_settings : dict
        DBSCAN parameters (eps, min_samples) per color.
    presence_duration_threshold : float
        Seconds a detection must persist to be considered stable.
    absence_duration_tolerance : float
        Seconds a detection may vanish before being dropped.
    stability_thresholds : dict
        Per-attribute stability thresholds for temporal filtering.
    smoothing_window_duration : float
        EWMA smoothing window in seconds.
    """

    use_multiple_perspectives: bool = USE_MULTIPLE_PERSPECTIVES
    aruco_settings: dict = ARUCO_SETTINGS
    pixel_to_world_offset: tuple[float, float] = PIXEL_TO_WORLD_OFFSET
    calibration_interval: float = CALIBRATION_INTERVAL
    hsv_limits: dict = HSV_LIMITS
    erode_dilate_iterations: int = ERODE_DILATE_ITERATIONS
    circle_contour_tolerance: float = CIRCLE_CONTOUR_TOLERANCE
    rectangle_contour_tolerance: float = RECTANGLE_CONTOUR_TOLERANCE
    square_contour_tolerance: float = SQUARE_CONTOUR_TOLERANCE
    square_length_threshold: float = SQUARE_LENGTH_THRESH
    clustering_settings: dict = CLUSTERING_SETTINGS
    presence_duration_threshold: float = PRESENCE_DURATION_THRESHOLD
    absence_duration_tolerance: float = ABSENCE_DURATION_TOLERANCE
    stability_thresholds: dict = STABILITY_THRESHOLDS
    smoothing_window_duration: float = SMOOTHING_WINDOW_DURATION


# ── Utilities ─────────────────────────────────────────────────────────


def get_ewma_weights(T: int, half_life: int = 10) -> list[float]:
    """Compute exponentially weighted moving average weights.

    Arguments
    ---------
    T : int
        Number of samples in the window.
    half_life : int
        Decay half-life in samples.

    Returns
    -------
    list[float]
        Normalised weights, oldest-first.
    """
    h = 1 / half_life
    p = lambda t: 2**(-h * (t-1)) / sum([2**(-h*s) for s in range(0, T)])  # noqa: E501, E731
    return [p(t) for t in range(1, T+1)][::-1]


# ── Detector ──────────────────────────────────────────────────────────


class Detector:
    """Multi-color block detection pipeline.

    Processes camera frames through HSV color filtering, morphological
    cleanup, contour extraction, shape classification (circle, rectangle,
    square), and pixel-to-world coordinate conversion.  Currently only
    square detection is active; circle and rectangle paths are disabled
    but retained for future use.

    Attributes
    ----------
    hsv_limits : dict
        Per-color HSV range arrays.
    erode_dilate_iterations : int
        Morphological iteration count.
    circle_contour_tolerance : float
        Circle area-ratio tolerance.
    rectangle_contour_tolerance : float
        Rectangle area-ratio tolerance.
    square_contour_tolerance : float
        Square aspect-ratio tolerance.
    square_length_threshold : float
        Minimum side length for valid squares.
    mapper : Mapper
        ArUco-based pixel-to-world coordinate mapper.
    bridge : cv_bridge.CvBridge
        ROS image message converter.
    curr_frame_idx : int
        Monotonically increasing frame counter.
    grip_analyzer : GripAnalyzer or None
        Depth-based grip quality analyser (initialised on demand).
    """

    red = (255, 0, 0)
    green = (0, 255, 0)
    blue = (0, 0, 255)
    yellow = (255, 255, 0)
    white = (255, 255, 255)
    orange = (255, 165, 0)

    # ── Lifecycle ─────────────────────────────────────────────────

    def __init__(
        self,
        detector_config: DetectorConfig,
        logger,
        clock,
        start_time: float
    ):
        """Initialise the detector with configuration and ROS handles.

        Arguments
        ---------
        detector_config : DetectorConfig
            Validated detection parameters.
        logger
            ROS-compatible logger.
        clock
            ROS clock for timestamping.
        start_time : float
            Node start time for elapsed-time computation.
        """
        self.hsv_limits = detector_config.hsv_limits
        self.erode_dilate_iterations = detector_config.erode_dilate_iterations
        self.circle_contour_tolerance = detector_config.circle_contour_tolerance
        self.rectangle_contour_tolerance = detector_config.rectangle_contour_tolerance
        self.square_contour_tolerance = detector_config.square_contour_tolerance
        self.square_length_threshold = detector_config.square_length_threshold
        self.clustering_settings = detector_config.clustering_settings
        self.presence_duration_threshold = detector_config.presence_duration_threshold
        self.absence_duration_tolerance = detector_config.absence_duration_tolerance
        self.stability_thresholds = detector_config.stability_thresholds
        self.smoothing_window_duration = detector_config.smoothing_window_duration

        self.logger = logger
        self.clock = clock
        self.start_time = start_time
        self.curr_frame_idx = 0

        self.estimated_rate = 15.0  # Hz

        self.mapper = Mapper(
            use_multiple_perspectives=detector_config.use_multiple_perspectives,
            aruco_settings=detector_config.aruco_settings,
            pixel_to_world_offset=detector_config.pixel_to_world_offset,
            calibration_interval=detector_config.calibration_interval,
            logger=logger
        )

        self.bridge = cv_bridge.CvBridge()

        self._depth_server_url = None
        self.grip_analyzer = None

    def get_t(self):
        """Return elapsed seconds since node start."""
        now = self.clock.now()
        return (now - self.start_time).nanoseconds * 1e-9

    # ── Public API ────────────────────────────────────────────────

    def perceive(self, img_msg) -> tuple[arr, list[ContourInfo], arr]:
        """Run the full detection pipeline on a single camera frame.

        Processes the image through color filtering, contour extraction,
        shape classification, and builds a per-color segmentation overlay.

        Arguments
        ---------
        img_msg
            ROS Image message (must be rgb8 encoding).

        Returns
        -------
        tuple[arr, list[ContourInfo], arr]
            (annotated_frame, contour_infos, segmentation_overlay).
        """
        frame, frame_hsv = self.process_img_msg(img_msg)
        segmentations = np.zeros(frame.shape, dtype=np.uint8)

        calibrated = self.mapper.ensure_valid_mapping(frame)
        if not calibrated:
            self.logger.warning(
                "Mapper not calibrated yet. Cannot perceive objects.")
            return frame, [], segmentations

        contour_infos = []
        overlap_count = np.zeros(frame.shape[:2], dtype=np.uint8)
        for color in self.hsv_limits.keys():
            mask = self.filter_color(frame_hsv, color)
            contours = self._get_contours(mask)

            for contour in contours:
                contour_info = self._process_contour(contour)
                if contour_info is not None:
                    contour_info.color = color
                    contour_infos.append(contour_info)

            rgb_color = None
            if color == Color.RED:
                rgb_color = self.red
            elif color == Color.GREEN:
                rgb_color = self.green
            elif color == Color.BLUE:
                rgb_color = self.blue
            elif color == Color.YELLOW:
                rgb_color = self.yellow
            elif color == Color.ORANGE:
                rgb_color = self.orange
            else:
                self.logger.warning(
                    f"Unknown color '{color}' for annotation.")
                rgb_color = (0, 0, 0)
            segmentations[mask > 0] = rgb_color

            overlap_count += (mask > 0).astype(np.uint8)

        segmentations[overlap_count > 1] = self.white
        h, w = segmentations.shape[:2]
        cv2.putText(
            segmentations,
            f'DETECTOR/SEGMENTATIONS ({w}x{h})', (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4,
            cv2.LINE_AA)

        self.curr_frame_idx += 1

        return frame, contour_infos, segmentations

    def init_depth_anything_model(
        self,
        model_id: str = 'depth-anything/Depth-Anything-V2-Base-hf',
        server_url: str = 'http://localhost:8000'
    ):
        """Configure the external depth estimation server connection.

        Arguments
        ---------
        model_id : str
            HuggingFace model identifier (informational only).
        server_url : str
            Base URL of the depth estimation FastAPI server.
        """
        from legobuilder.vision.grip_analyzer import GripAnalyzer

        self._depth_server_url = server_url
        self.grip_analyzer = GripAnalyzer()
        self.logger.info(f"Depth server URL: {server_url}")

    def analyze_grip(
        self, color_frame: np.ndarray, request_id: str = ''
    ):
        """Run depth estimation via external server and grip analysis.

        Encodes the frame as JPEG, sends it to the depth server, and
        runs the grip analyser on the returned depth map.

        Arguments
        ---------
        color_frame : np.ndarray
            RGB image from the end-effector camera.
        request_id : str
            Optional identifier for correlating request/response.

        Returns
        -------
        tuple[GripAnalysisResult, np.ndarray or None]
            (result, depth_map) where *depth_map* is uint8 or
            *None* on failure.
        """
        import urllib.request
        import urllib.parse
        import cv2
        from legobuilder.vision.grip_analyzer import (
            GripAnalysisResult, GripQuality)

        if self._depth_server_url is None:
            return (
                GripAnalysisResult(quality=GripQuality.NO_FRAME),
                None)

        if not self._check_depth_server():
            self.logger.warn(
                "Depth server not reachable, try again shortly")
            return (
                GripAnalysisResult(quality=GripQuality.NO_FRAME),
                None)

        _, jpeg_bytes = cv2.imencode(
            '.jpg',
            cv2.cvtColor(color_frame, cv2.COLOR_RGB2BGR))

        boundary = b'----DepthBoundary'
        body = (
            b'--' + boundary + b'\r\n'
            b'Content-Disposition: form-data;'
            b' name="file"; filename="frame.jpg"\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + jpeg_bytes.tobytes()
            + b'\r\n--' + boundary + b'--\r\n'
        )
        qs = urllib.parse.urlencode({'request_id': request_id})
        req = urllib.request.Request(
            f"{self._depth_server_url}/depth?{qs}",
            data=body,
            headers={
                'Content-Type':
                    f'multipart/form-data;'
                    f' boundary={boundary.decode()}'},
            method='POST',
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                dh = int(resp.headers['X-Depth-Height'])
                dw = int(resp.headers['X-Depth-Width'])
                depth_map = np.frombuffer(
                    resp.read(), dtype=np.uint8).reshape(dh, dw)
        except Exception as e:
            self.logger.error(
                f"Depth server request failed: {e}")
            return (
                GripAnalysisResult(quality=GripQuality.NO_FRAME),
                None)

        return self.grip_analyzer.analyze(depth_map), depth_map

    def draw_annotated_shape_contour(
        self, frame: arr, contour_info: ContourInfo
    ):
        """Draw shape outline and world-coordinate label on the frame.

        Arguments
        ---------
        frame : arr
            RGB image to annotate (modified in-place).
        contour_info : ContourInfo
            Detected shape info with pixel and world coordinates.
        """
        if contour_info.is_circle:
            (ur, vr) = contour_info.center_uv
            radius = contour_info.radius
            center_xy = contour_info.center_xy

            cv2.circle(
                frame, (ur, vr), int(radius), self.yellow, 2)
            cv2.circle(frame, (ur, vr), 3, self.red, -1)

            cv2.putText(
                frame,
                f"({center_xy[0]:.2f}, {center_xy[1]:.2f})",
                (ur - 60, vr - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (255, 0, 0), 3, cv2.LINE_AA)

        elif contour_info.is_rectangle:
            (ur, vr) = contour_info.center_uv
            corner_uvs = contour_info.corner_uvs
            center_xy = contour_info.center_xy

            for i in range(len(corner_uvs)):
                u1, v1 = corner_uvs[i]
                u2, v2 = corner_uvs[(i+1) % len(corner_uvs)]
                cv2.line(
                    frame, (u1, v1), (u2, v2), self.yellow, 2)
            cv2.circle(frame, (ur, vr), 3, self.red, -1)

            angle_deg = np.degrees(contour_info.angle)
            cv2.putText(
                frame,
                f"({center_xy[0]:.2f}, {center_xy[1]:.2f}),"
                f" {angle_deg:.1f} deg",
                (ur - 60, vr - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (255, 0, 0), 3, cv2.LINE_AA)

        elif contour_info.is_square:
            (ur, vr) = contour_info.center_uv
            corner_uvs = contour_info.corner_uvs
            center_xy = contour_info.center_xy

            for i in range(len(corner_uvs)):
                u1, v1 = corner_uvs[i]
                u2, v2 = corner_uvs[(i+1) % len(corner_uvs)]
                cv2.line(
                    frame, (u1, v1), (u2, v2), self.yellow, 2)
            cv2.circle(frame, (ur, vr), 3, self.red, -1)

            angle_deg = np.degrees(contour_info.angle)
            cv2.putText(
                frame,
                f"({center_xy[0]:.2f}, {center_xy[1]:.2f}),"
                f" {angle_deg:.1f} deg",
                (ur - 60, vr - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (255, 0, 0), 3, cv2.LINE_AA)

        else:
            self.logger.warning(
                "Contour is neither circle nor rectangle?")

    # ── Color Filtering ───────────────────────────────────────────

    def process_img_msg(self, msg) -> tuple[arr, arr]:
        """Convert a ROS Image message to RGB and HSV arrays.

        Arguments
        ---------
        msg
            ROS Image message (must use rgb8 encoding).

        Returns
        -------
        tuple[arr, arr]
            (rgb_frame, hsv_frame).
        """
        assert(msg.encoding == "rgb8")
        frame = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        return frame, frame_hsv

    def filter_color(self, frame_hsv: arr, color: Color) -> arr | None:
        """Apply HSV thresholding and morphological cleanup for one color.

        Arguments
        ---------
        frame_hsv : arr
            HSV image.
        color : Color
            Target color to filter.

        Returns
        -------
        arr or None
            Binary mask, or *None* if no HSV limits for *color*.
        """
        if color not in self.hsv_limits:
            self.logger.warning(
                f"HSV limits for color '{color}' not found.")
            return None
        min_limits = self.hsv_limits[color][:, 0]
        max_limits = self.hsv_limits[color][:, 1]
        binary = cv2.inRange(frame_hsv, min_limits, max_limits)

        # Open-close-open to remove noise then fill gaps
        iters = self.erode_dilate_iterations
        binary = cv2.erode(binary, None, iterations=iters)
        binary = cv2.dilate(binary, None, iterations=2*iters)
        binary = cv2.erode(binary, None, iterations=iters)

        return binary

    # ── Contour Extraction ────────────────────────────────────────

    def _get_contours(self, binary: arr) -> list[arr]:
        """Extract external contours from a binary mask.

        Arguments
        ---------
        binary : arr
            Binary uint8 mask from color filtering.

        Returns
        -------
        list[arr]
            List of OpenCV contour arrays.
        """
        # iters = self.erode_dilate_iterations
        # binary = cv2.erode( binary, None, iterations=iters)
        # binary = cv2.dilate(binary, None, iterations=2*iters)
        # binary = cv2.erode( binary, None, iterations=iters)

        (contours, hierarchy) = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        return contours

    # ── Shape Classification ──────────────────────────────────────

    def _process_contour(self, contour: arr) -> ContourInfo | None:
        """Classify a single contour as circle, rectangle, or square.

        Uses nested classifier functions that compare geometric
        properties (area ratios, aspect ratios) against configured
        tolerances.  Currently only the square classifier is active.

        Arguments
        ---------
        contour : arr
            Single OpenCV contour array.

        Returns
        -------
        ContourInfo or None
            Classified shape info, or *None* if unrecognised.
        """
        def is_contour_circle(
            contour: arr, tolerance
        ) -> tuple[bool, CircleContourInfo]:
            """Test whether contour is circular via area ratio."""
            ((ur, vr), radius) = cv2.minEnclosingCircle(contour)
            ur = int(ur)
            vr = int(vr)
            radius = int(radius)

            theoretical_area = np.pi * (radius ** 2)
            actual_area = cv2.contourArea(contour)
            is_circle = (
                abs(theoretical_area - actual_area)
                / theoretical_area < tolerance)

            if not is_circle:
                return is_circle, None

            center_xy = self.mapper.pixel2world(ur, vr)
            circle_contour_info = CircleContourInfo(
                t=self.get_t(),
                frame_idx=self.curr_frame_idx,
                is_circle=True,
                center_uv=(ur, vr),
                radius=radius,
                center_xy=center_xy
            )

            return is_circle, circle_contour_info

        def is_contour_rectangle(
            contour: arr, tolerance: float
        ) -> tuple[bool, RectangleContourInfo]:
            """Test whether contour is rectangular via area ratio.

            Computes the long-edge orientation angle and converts to
            a Z-axis quaternion for the brain's coordinate system.
            """
            rect = cv2.minAreaRect(contour)
            (ur, vr), (width, length), angle = rect
            corners = cv2.boxPoints(rect)

            # Rectangularity: ratio of enclosing circle to rect area
            ((cu, cv), radius) = cv2.minEnclosingCircle(contour)
            circle_area = np.pi * (radius ** 2)
            rectangle_area = width * length
            is_rectangle = (
                abs(circle_area - rectangle_area)
                / rectangle_area > (1 - tolerance))

            if not is_rectangle:
                return is_rectangle, None

            corner_uvs = [
                (int(c[0]), int(c[1])) for c in corners]
            corner_xys = [
                self.mapper.pixel2world(c[0], c[1])
                for c in corners]
            center_xy = self.mapper.pixel2world(
                int(ur), int(vr))

            bottom_corner_index = np.argmin(
                [c[1] for c in corner_xys])
            bottom_corner = corner_xys[bottom_corner_index]

            dists = []
            for i, c in enumerate(corner_xys):
                if i != bottom_corner_index:
                    dist = np.sqrt(
                        (c[0] - bottom_corner[0])**2
                        + (c[1] - bottom_corner[1])**2)
                    dists.append(dist)
                else:
                    dists.append(0)

            # 2nd largest distance = long edge corner
            long_edge_index = np.argsort(dists)[2]

            delta_x = (corner_xys[long_edge_index][0]
                       - bottom_corner[0])
            delta_y = (corner_xys[long_edge_index][1]
                       - bottom_corner[1])
            angle = np.arctan2(delta_y, delta_x)
            if angle > np.pi / 2:
                angle -= np.pi

            half_angle = angle / 2.0
            qx = 0.0
            qy = 0.0
            qz = np.sin(half_angle)
            qw = np.cos(half_angle)
            quaternion = (qx, qy, qz, qw)

            rectangle_contour_info = RectangleContourInfo(
                t=self.get_t(),
                frame_idx=self.curr_frame_idx,
                is_rectangle=True,
                center_uv=(int(ur), int(vr)),
                center_xy=center_xy,
                length=length,
                width=width,
                corner_uvs=corner_uvs,
                corner_xys=corner_xys,
                angle=angle,
                quaternion=quaternion
            )

            return is_rectangle, rectangle_contour_info

        def is_contour_square(
            contour: arr, tolerance: float
        ) -> tuple[bool, RectangleContourInfo]:
            """Test whether contour is a square block.

            Similar to rectangle test but also checks aspect ratio
            proximity to 1.0 and applies a minimum side-length gate.
            """
            rect = cv2.minAreaRect(contour)
            (ur, vr), (width, length), angle = rect
            corners = cv2.boxPoints(rect)

            ((cu, cv), radius) = cv2.minEnclosingCircle(contour)
            circle_area = np.pi * (radius ** 2)
            rectangle_area = width * length
            is_rectangle = (
                abs(circle_area - rectangle_area)
                / rectangle_area > (1 - tolerance))

            if not is_rectangle:
                return is_rectangle, None

            corner_uvs = [
                (int(c[0]), int(c[1])) for c in corners]
            corner_xys = [
                self.mapper.pixel2world(c[0], c[1])
                for c in corners]
            center_xy = self.mapper.pixel2world(
                int(ur), int(vr))

            bottom_corner_index = np.argmin(
                [c[1] for c in corner_xys])
            bottom_corner = corner_xys[bottom_corner_index]

            remaining_corners = [
                c for i, c in enumerate(corner_xys)
                if i != bottom_corner_index]
            right_corner_index = np.argmax(
                [c[0] for c in remaining_corners])
            right_corner = remaining_corners[right_corner_index]

            delta_x = right_corner[0] - bottom_corner[0]
            delta_y = right_corner[1] - bottom_corner[1]
            angle = np.arctan2(delta_y, delta_x)

            side_length = np.sqrt(
                (right_corner[0] - bottom_corner[0])**2
                + (right_corner[1] - bottom_corner[1])**2)
            if side_length < self.square_length_threshold:
                # self.logger.info(f"is_square_contour: side length {side_length:.3f} below threshold {self.square_length_threshold}, not a square")
                return False, None

            if angle > np.pi / 2:
                angle -= np.pi / 2
            elif angle < 0:
                angle += np.pi / 2

            half_angle = angle / 2.0
            qx = 0.0
            qy = 0.0
            qz = np.sin(half_angle)
            qw = np.cos(half_angle)
            quaternion = (qx, qy, qz, qw)

            square_contour_info = SquareContourInfo(
                t=self.get_t(),
                frame_idx=self.curr_frame_idx,
                is_square=True,
                center_uv=(int(ur), int(vr)),
                center_xy=center_xy,
                size=length,
                corner_uvs=corner_uvs,
                corner_xys=corner_xys,
                angle=angle,
                quaternion=quaternion
            )

            aspect_ratio = (
                max(width, length) / min(width, length))
            if abs(aspect_ratio - 1) < tolerance:
                return True, square_contour_info
            else:
                # self.logger.info(f"is_square_contour: aspect ratio {aspect_ratio:.3f} not close enough to 1, not a square")
                return False, None

        # is_circle, circle_contour_info = is_contour_circle(contour, self.circle_contour_tolerance)
        is_circle = False  # Only detecting blocks

        # is_rectangle, rectangle_contour_info = is_contour_rectangle(contour, self.rectangle_contour_tolerance)
        is_rectangle = False

        is_square, square_contour_info = is_contour_square(
            contour, self.square_contour_tolerance)
        # is_square = False # Only detecting blocks, not distinguishing squares vs rectangles

        if sum([is_circle, is_rectangle, is_square]) > 1:
            self.logger.warning(
                "Contour is two of (circle, rectangle, square?")

        if is_circle and circle_contour_info is not None:
            return circle_contour_info
        elif is_rectangle and rectangle_contour_info is not None:
            return rectangle_contour_info
        elif is_square and square_contour_info is not None:
            return square_contour_info

    # ── Depth / Grip Helpers ──────────────────────────────────────

    def _check_depth_server(self) -> bool:
        """Check if the external depth server is reachable and ready."""
        import urllib.request
        try:
            req = urllib.request.Request(
                f"{self._depth_server_url}/health", method='GET')
            with urllib.request.urlopen(req, timeout=1) as resp:
                return b'"ready":true' in resp.read()
        except Exception:
            return False

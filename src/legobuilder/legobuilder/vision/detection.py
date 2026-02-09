import numpy as np
from numpy import ndarray as arr
import cv2
import cv_bridge

from pydantic import BaseModel
from collections import defaultdict

from legobuilder.vision.schemas import (
    ContourInfo,
    CircleContourInfo,
    RectangleContourInfo,
    ObjectType, Object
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
    BUFFER_DURATION,
    CLUSTERING_SETTINGS,
    PRESENCE_DURATION_THRESHOLD,
    ABSENCE_DURATION_TOLERANCE,
    STABILITY_THRESHOLDS,
    SMOOTHING_WINDOW_DURATION,
)

class DetectorConfig(BaseModel):
    use_multiple_perspectives: bool = USE_MULTIPLE_PERSPECTIVES
    aruco_settings: dict = ARUCO_SETTINGS
    pixel_to_world_offset: tuple[float, float] = PIXEL_TO_WORLD_OFFSET
    hsv_limits: dict = HSV_LIMITS
    erode_dilate_iterations: int = ERODE_DILATE_ITERATIONS
    circle_contour_tolerance: float = CIRCLE_CONTOUR_TOLERANCE
    rectangle_contour_tolerance: float = RECTANGLE_CONTOUR_TOLERANCE
    buffer_duration: float = BUFFER_DURATION
    clustering_settings: dict = CLUSTERING_SETTINGS
    presence_duration_threshold: float = PRESENCE_DURATION_THRESHOLD
    absence_duration_tolerance: float = ABSENCE_DURATION_TOLERANCE
    stability_thresholds: dict = STABILITY_THRESHOLDS
    smoothing_window_duration: float = SMOOTHING_WINDOW_DURATION

def get_ewma_weights(T: int, half_life: int = 10) -> list[float]:
    h = 1 / half_life
    p = lambda t: 2**(-h * (t-1)) / sum([2**(-h*s) for s in range(0, T)])
    return [p(t) for t in range(1, T+1)][::-1]

class Detector:
    red    = (255,   0,   0)
    green  = (  0, 255,   0)
    blue   = (  0,   0, 255)
    yellow = (255, 255,   0)
    white  = (255, 255, 255)
    
    def __init__(
        self,
        detector_config: DetectorConfig,
        logger,
        clock,
        start_time: float
    ):
        self.object_buffer = {} # ObjectType: [Object]

        
        self.hsv_limits = detector_config.hsv_limits
        self.erode_dilate_iterations = detector_config.erode_dilate_iterations
        self.circle_contour_tolerance = detector_config.circle_contour_tolerance
        self.rectangle_contour_tolerance = detector_config.rectangle_contour_tolerance
        self.clustering_settings = detector_config.clustering_settings
        self.presence_duration_threshold = detector_config.presence_duration_threshold
        self.absence_duration_tolerance = detector_config.absence_duration_tolerance
        self.buffer_duration = detector_config.buffer_duration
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
            logger = logger
        )
        
        self.bridge = cv_bridge.CvBridge()

    def get_t(self):
        now = self.clock.now()
        return (now - self.start_time).nanoseconds * 1e-9

    def process_img_msg(self, msg) -> tuple[arr, arr]:
        assert(msg.encoding == "rgb8")
        frame = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        return frame, frame_hsv
    
    def filter_color(self, frame_hsv: arr, color: str) -> arr | None:
        if color not in self.hsv_limits:
            self.logger.warning(f"HSV limits for color '{color}' not found.")
            return None
        min_limits = self.hsv_limits[color][:, 0]
        max_limits = self.hsv_limits[color][:, 1]
        binary = cv2.inRange(frame_hsv, min_limits, max_limits)
        return binary
    
    def _get_contours(self, binary: arr) -> list[arr]:
        iters = self.erode_dilate_iterations
        binary = cv2.erode( binary, None, iterations=iters)
        binary = cv2.dilate(binary, None, iterations=2*iters)
        binary = cv2.erode( binary, None, iterations=iters)

        (contours, hierarchy) = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # TODO: send hierarchy when needed in future
        return contours
    
    def _process_contour(self, contour: arr) -> ContourInfo | None:
        def is_contour_circle(
            contour: arr, tolerance
        ) -> tuple[bool, CircleContourInfo]:
            ((ur, vr), radius) = cv2.minEnclosingCircle(contour)
            ur     = int(ur)
            vr     = int(vr)
            radius = int(radius)
            
            theoretical_area = np.pi * (radius ** 2)
            actual_area = cv2.contourArea(contour)
            is_circle = abs(theoretical_area - actual_area) / theoretical_area < tolerance
            
            if not is_circle:
                return is_circle, None
            
            center_xy: tuple[float, float] = self.mapper.pixel2world(ur, vr)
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
            rect = cv2.minAreaRect(contour)
            (ur, vr), (width, length), angle = rect
            corners = cv2.boxPoints(rect)
            
            # Check if area of enclosed circle much different than area of rectangle
            ((cu, cv), radius) = cv2.minEnclosingCircle(contour)
            circle_area = np.pi * (radius ** 2)
            rectangle_area = width * length
            is_rectangle = abs(circle_area - rectangle_area) / rectangle_area > (1 - tolerance)
            
            if not is_rectangle:
                return is_rectangle, None
            
            corner_uvs = [(int(c[0]), int(c[1])) for c in corners]
            corner_xys = [self.mapper.pixel2world(c[0], c[1]) for c in corners]
            center_xy: tuple[float, float] = self.mapper.pixel2world(int(ur), int(vr))
            
            # Find corner xy with lowest y
            bottom_corner_index = np.argmin([c[1] for c in corner_xys])
            bottom_corner = corner_xys[bottom_corner_index]
            
            # Find distance to other corners
            dists = []
            for i, c in enumerate(corner_xys):
                if i != bottom_corner_index:
                    dist = np.sqrt((c[0] - bottom_corner[0])**2 + (c[1] - bottom_corner[1])**2)
                    dists.append(dist)
                else:
                    dists.append(0)  # Ignore self distance
            
            # Get index of long edge corner
            long_edge_index = np.argsort(dists)[2]  # 2nd largest distance

            # Get the angle between the bottom corner and the second corner of the long edge using atan2
            delta_x = corner_xys[long_edge_index][0] - bottom_corner[0]
            delta_y = corner_xys[long_edge_index][1] - bottom_corner[1]
            angle = np.arctan2(delta_y, delta_x)  # radians
            
            # Compute quaternion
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
        
        is_circle, circle_contour_info = is_contour_circle(contour, self.circle_contour_tolerance)
        is_rectangle, rectangle_contour_info = is_contour_rectangle(contour, self.rectangle_contour_tolerance)
        
        if is_circle and is_rectangle:
            self.logger.warning("Contour is both circle and rectangle?")
        
        if is_circle and circle_contour_info is not None:
            return circle_contour_info
        elif is_rectangle and rectangle_contour_info is not None:
            return rectangle_contour_info
    
    def _update_buffers(self, contour_infos: list[ContourInfo]):
        for contour_info in contour_infos:
            if contour_info.is_circle:
                obj = Object(
                    t=contour_info.t,
                    frame_idx=contour_info.frame_idx,
                    obj_type=ObjectType.DISK,
                    center_xyz=[contour_info.center_xy[0], contour_info.center_xy[1], 0.0],
                    contour_info=contour_info
                )
            elif contour_info.is_rectangle:
                obj = Object(
                    t=contour_info.t,
                    frame_idx=contour_info.frame_idx,
                    obj_type=ObjectType.STRIP,
                    center_xyz=[contour_info.center_xy[0], contour_info.center_xy[1], 0.0],
                    quaternion=contour_info.quaternion,
                    contour_info=contour_info
                )
            else:
                continue
            if obj.obj_type not in self.object_buffer:
                self.object_buffer[obj.obj_type] = []
            self.object_buffer[obj.obj_type].append(obj)
        
        t = self.get_t()
        for obj_type in self.object_buffer:
            while len(self.object_buffer[obj_type]) > 0 and \
              t - self.object_buffer[obj_type][0].t > self.buffer_duration:
                self.object_buffer[obj_type].pop(0)

    def _cluster_bufferred_objects(self, obj_type: ObjectType):
        if obj_type not in self.clustering_settings:
            self.logger.warning(f"Clustering settings for object type '{obj_type}' not found.")
        
        obj_centers = []
        for obj in self.object_buffer.get(obj_type, []):
            obj_centers.append(np.array(obj.center_xyz))
            
        if len(obj_centers) == 0:
            return
        
        settings = self.clustering_settings[obj_type]
        labels = DBSCAN(     # Cluster labels for each point in the buffer
            eps=settings['eps'], 
            min_samples=settings['min_samples']
        ).fit(np.array(obj_centers)).labels_
        labels = [int(label) if label != -1 else None for label in labels]

        for i, obj in enumerate(self.object_buffer.get(obj_type, [])):
            obj.obj_label = labels[i]
    
    def _detect(self) -> list[Object]:
        t = self.get_t()
        
        detected_objects: list[Object] = []
        
        for obj_type, b_objs in self.object_buffer.items():
            label_to_buffered = defaultdict(list)
            for b_obj in b_objs:
                if b_obj.obj_label is not None:
                    label_to_buffered[b_obj.obj_label].append(b_obj)
            
            for label, l_objs in label_to_buffered.items():
                # 1. Sort by time to ensure consecutive processing works correctly
                l_objs.sort(key=lambda x: x.t)

                # 2. Compute Smoothed "Moving Averages" for every point
                smoothed_pos = []
                smoothed_quat = []

                for i, current_obj in enumerate(l_objs):
                    # Find all objects within the time window [t_current - window, t_current]
                    window_objs = [
                        o for o in l_objs 
                        if current_obj.t - self.smoothing_window_duration <= o.t <= current_obj.t
                    ]

                    # --- Average Position ---
                    avg_xyz = np.mean([o.center_xyz for o in window_objs], axis=0)
                    smoothed_pos.append(avg_xyz)

                    # --- Average Quaternion ---
                    # Naive averaging of quaternions: Sum and normalize. 
                    # (Sufficient for stability checks where rotations are clustered)
                    if current_obj.quaternion is not None:
                        # Collect valid quaternions in the window
                        valid_quats = [o.quaternion for o in window_objs if o.quaternion is not None]
                        if valid_quats:
                            sum_q = np.sum(valid_quats, axis=0)
                            norm = np.linalg.norm(sum_q)
                            if norm > 0:
                                avg_q = sum_q / norm
                                smoothed_quat.append(avg_q)
                            else:
                                smoothed_quat.append(current_obj.quaternion)
                        else:
                            smoothed_quat.append(None)
                    else:
                        smoothed_quat.append(None)

                # 3. Calculate Displacement between *Consecutive Smoothed Points*
                pos_displacement = 0.0
                quaternion_displacement = 0.0

                for i in range(1, len(l_objs)):
                    # Position Distance
                    pos_displacement += np.linalg.norm(
                        smoothed_pos[i] - smoothed_pos[i-1]
                    )

                    # Quaternion Distance
                    if smoothed_quat[i] is not None and smoothed_quat[i-1] is not None:
                        quaternion_displacement += np.linalg.norm(
                            smoothed_quat[i] - smoothed_quat[i-1]
                        )

                # 4. Check Presence / Time Gaps (Existing Logic)
                is_present = True
                
                # Check A: Has it been seen recently?
                if t - l_objs[-1].t >= self.presence_duration_threshold:
                    is_present = False
                
                # Check B: Are there gaps within the buffer?
                for i in range(1, len(l_objs)):
                    dt = l_objs[i].t - l_objs[i - 1].t
                    if dt > self.absence_duration_tolerance:
                        is_present = False
                        break
                
                # 5. Final Threshold Check
                pos_disp_check = pos_displacement < self.stability_thresholds[obj_type]['position']
                q_disp_check = quaternion_displacement < self.stability_thresholds[obj_type]['quaternion']
                
                # Note: We return the *last raw object* (l_objs[-1]), 
                # not the smoothed average, as the detection result.
                if pos_disp_check and q_disp_check and is_present:
                    detected_objects.append(l_objs[-1])

        return detected_objects
    
    def draw_annotated_shape_contour(
        self, frame: arr, contour_info: ContourInfo
    ):
        if contour_info.is_circle:
            (ur, vr) = contour_info.center_uv
            radius = contour_info.radius
            center_xy = contour_info.center_xy
        
            cv2.circle(frame, (ur, vr), int(radius), self.yellow,  2)
            cv2.circle(frame, (ur, vr), 3,           self.red,    -1)
            
            cv2.putText(
                frame, 
                f"({center_xy[0]:.2f}, {center_xy[1]:.2f})", 
                (ur-50, vr-15), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 0, 0), 2, cv2.LINE_AA)
            
        elif contour_info.is_rectangle:
            (ur, vr) = contour_info.center_uv
            corner_uvs = contour_info.corner_uvs
            center_xy = contour_info.center_xy
            
            for i in range(len(corner_uvs)):
                u1, v1 = corner_uvs[i]
                u2, v2 = corner_uvs[(i+1) % len(corner_uvs)]
                cv2.line(frame, (u1, v1), (u2, v2), self.yellow, 2)
            cv2.circle(frame, (ur, vr), 3, self.red, -1)
            
            cv2.putText(
                frame, 
                f"({center_xy[0]:.2f}, {center_xy[1]:.2f}), {np.degrees(contour_info.angle):.1f} deg", 
                (ur-50, vr-15), 
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 0, 0), 2, cv2.LINE_AA
            )
                
        else:
            self.logger.warning("Contour is neither circle nor rectangle?")
    
    def perceive(self, img_msg) -> tuple[arr, list[ContourInfo]]:
        """
        Perceive objects without buffering or detection.
        Returns raw contour info for brain node to process.

        Args:
            img_msg: ROS Image message

        Returns:
            Tuple of (processed frame, list of ContourInfo)
        """
        frame, frame_hsv = self.process_img_msg(img_msg)

        calibrated = self.mapper.ensure_valid_mapping(frame)
        if not calibrated:
            self.logger.warning("Mapper not calibrated yet. Cannot perceive objects.")
            return frame, []

        color = 'orange'

        mask = self.filter_color(frame_hsv, color)
        contours = self._get_contours(mask)

        contour_infos = []
        for contour in contours:
            contour_info = self._process_contour(contour)
            if contour_info is not None:
                contour_infos.append(contour_info)

        self.curr_frame_idx += 1

        return frame, contour_infos

    def detect_objects(self, img_msg) -> list[Object]:
        """
        Full detection pipeline (for backward compatibility).
        Perceives, buffers, clusters, and detects objects.
        
        NOTE: this method is deprecated and is currently unused.
        """
        frame, frame_hsv = self.process_img_msg(img_msg)

        calibrated = self.mapper.ensure_valid_mapping(frame)
        if not calibrated:
            self.logger.warning("Mapper not calibrated yet. Cannot detect objects.")
            return []

        color = 'orange'

        # Perceive objects
        mask = self.filter_color(frame_hsv, color)
        contours = self._get_contours(mask)
        for contour in contours:
            contour_info = self._process_contour(contour)
            if contour_info is None:
                continue

            self._update_buffers([contour_info])
            self.draw_annotated_shape_contour(frame, contour_info)

        # Detect objects (via clustering)
        for obj_type in ObjectType:
            self._cluster_bufferred_objects(obj_type)
        detected_objects: list[Object] = self._detect()

        self.curr_frame_idx += 1

        return detected_objects
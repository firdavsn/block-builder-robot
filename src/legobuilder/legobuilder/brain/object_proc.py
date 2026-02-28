"""
Processing module for brain node.
Handles buffering, clustering, and detection of objects.
"""

import cv2
import numpy as np
from collections import defaultdict
from sklearn.cluster import DBSCAN

from legobuilder.schemas import ObjectType, Object

from legobuilder.config import (
    BLOCK_DIMS,
    BUFFER_DURATION,
    CLUSTERING_SETTINGS,
    STABILITY_THRESHOLDS,
    PRESENCE_DURATION_THRESHOLD,
    ABSENCE_DURATION_TOLERANCE,
    SMOOTHING_WINDOW_DURATION,
)

# Colors for detection visualization (RGB)
_OBJ_COLORS = {
    ObjectType.YELLOW_BLOCK: (255, 255, 0),
    ObjectType.BLUE_BLOCK:   (0, 0, 255),
    ObjectType.GREEN_BLOCK:  (0, 255, 0),
    ObjectType.RED_BLOCK:    (255, 0, 0),
    ObjectType.DISK:         (255, 165, 0),
    ObjectType.STRIP:        (128, 128, 128),
}


class ObjectProcessor:
    """
    Processes contour information into detected objects.
    Handles buffering, clustering, and stability detection.
    """

    def __init__(self, logger, get_t_func):
        """
        Args:
            logger: ROS logger for logging messages
            get_t_func: Function that returns current time in seconds
        """
        self.logger = logger
        self.get_t = get_t_func

        # Buffer state
        self.object_buffer: dict[ObjectType, list[Object]] = {}

        # Configuration
        self.buffer_duration = BUFFER_DURATION
        self.clustering_settings = CLUSTERING_SETTINGS
        self.stability_thresholds = STABILITY_THRESHOLDS
        self.presence_duration_threshold = PRESENCE_DURATION_THRESHOLD
        self.absence_duration_tolerance = ABSENCE_DURATION_TOLERANCE
        self.smoothing_window_duration = SMOOTHING_WINDOW_DURATION

    def update_buffers(self, objects: list[Object]):
        """
        Add new objects to the buffer and prune old entries.

        Args:
            objects: List of Object instances to add to buffer
        """
        for obj in objects:
            if obj.obj_type not in self.object_buffer:
                self.object_buffer[obj.obj_type] = []
            self.object_buffer[obj.obj_type].append(obj)

        # Prune old entries
        t = self.get_t()
        for obj_type in self.object_buffer:
            while len(self.object_buffer[obj_type]) > 0 and \
              t - self.object_buffer[obj_type][0].t > self.buffer_duration:
                self.object_buffer[obj_type].pop(0)

    def cluster_buffered_objects(self, obj_type: ObjectType):
        """
        Cluster buffered objects using DBSCAN.
        Updates obj_label field of objects in buffer.

        Args:
            obj_type: The type of object to cluster
        """
        if obj_type not in self.clustering_settings:
            self.logger.warning(f"Clustering settings for object type '{obj_type}' not found.")
            return

        obj_centers = []
        for obj in self.object_buffer.get(obj_type, []):
            obj_centers.append(np.array(obj.center_xyz))

        if len(obj_centers) == 0:
            return

        settings = self.clustering_settings[obj_type]
        labels = DBSCAN(
            eps=settings['eps'],
            min_samples=settings['min_samples']
        ).fit(np.array(obj_centers)).labels_
        labels = [int(label) if label != -1 else None for label in labels]

        for i, obj in enumerate(self.object_buffer.get(obj_type, [])):
            obj.obj_label = labels[i]

    def _intersect_corners(self, objects: list['Object']):
        """
        Intersect rectangle corners from multiple observations to get a tighter bound.

        Args:
            objects: List of Objects from a cluster (all with corner_xys)

        Returns:
            (center_xyz, quaternion, corner_xys) tuple, or None on failure
        """
        # Collect corner_xys from all objects that have them
        polys = []
        for obj in objects:
            if obj.corner_xys is not None and len(obj.corner_xys) >= 3:
                poly = np.asarray(obj.corner_xys, dtype=np.float32)
                # Ensure convex ordering for intersectConvexConvex
                hull = cv2.convexHull(poly)
                polys.append(hull.reshape(-1, 2))

        if len(polys) < 2:
            return None

        # Iteratively intersect all polygons
        intersection = polys[0].reshape(-1, 1, 2)
        for poly in polys[1:]:
            ret, result = cv2.intersectConvexConvex(
                intersection,
                poly.reshape(-1, 1, 2)
            )
            if ret < 1e-10 or result is None or len(result) < 3:
                return None
            intersection = result

        # intersection shape is (N, 1, 2) — reshape to (N, 2)
        pts = intersection.reshape(-1, 2).astype(np.float32)

        # Get minAreaRect from the intersection polygon
        rect = cv2.minAreaRect(pts)
        (cx, cy), (w, h), _ = rect
        corners = cv2.boxPoints(rect)

        # Replicate angle/quaternion logic from detection.py:179-208
        corner_xys = [(float(c[0]), float(c[1])) for c in corners]

        # Find corner with lowest y
        bottom_corner_index = int(np.argmin([c[1] for c in corner_xys]))
        bottom_corner = corner_xys[bottom_corner_index]

        # Find distances to other corners
        dists = []
        for i, c in enumerate(corner_xys):
            if i != bottom_corner_index:
                dist = np.sqrt((c[0] - bottom_corner[0])**2 + (c[1] - bottom_corner[1])**2)
                dists.append(dist)
            else:
                dists.append(0.0)

        # Get index of long edge corner (2nd largest distance)
        long_edge_index = int(np.argsort(dists)[2])

        # Angle between bottom corner and long edge partner
        delta_x = corner_xys[long_edge_index][0] - bottom_corner[0]
        delta_y = corner_xys[long_edge_index][1] - bottom_corner[1]
        angle = np.arctan2(delta_y, delta_x)
        if angle > np.pi / 2:
            angle -= np.pi

        # Quaternion from half-angle (rotation about z-axis)
        half_angle = angle / 2.0
        quaternion = (0.0, 0.0, float(np.sin(half_angle)), float(np.cos(half_angle)))

        center_xyz = (float(cx), float(cy), 0.0)
        return center_xyz, quaternion, corner_xys

    def render_detections(self, detected_objects: list[Object]) -> np.ndarray:
        """
        Render a top-down bird's-eye view of detected objects.

        Returns:
            480x640 RGB numpy array
        """
        IMG_H, IMG_W = 1080, 1920
        # Match camera FOV from ArUco calibration (mapping.py)
        WORLD_X_MIN, WORLD_X_MAX = 0.18, 1.48
        WORLD_Y_MIN, WORLD_Y_MAX = 0.04, 0.68

        def w2p(wx, wy):
            px = int((wx - WORLD_X_MIN) / (WORLD_X_MAX - WORLD_X_MIN) * IMG_W)
            py = int((1.0 - (wy - WORLD_Y_MIN) / (WORLD_Y_MAX - WORLD_Y_MIN)) * IMG_H)
            return (px, py)

        canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        
        cv2.putText(canvas, f'BRAIN/DETECTIONS ({IMG_W}x{IMG_H})', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4, cv2.LINE_AA)

        for obj in detected_objects:
            color = _OBJ_COLORS.get(obj.obj_type, (255, 255, 255))

            if obj.corner_xys is not None and len(obj.corner_xys) >= 3:
                # Draw filled polygon from world-coord corners
                pts = np.array(
                    [w2p(c[0], c[1]) for c in obj.corner_xys],
                    dtype=np.int32
                )
                cv2.fillPoly(canvas, [pts], color)
            else:
                # Fallback: draw rotated square from center + angle
                cx, cy = obj.center_xyz[0], obj.center_xyz[1]
                half = BLOCK_DIMS['thickness'] / 2.0

                # Extract yaw from angle
                yaw = obj.angle

                # 4 corners of a square rotated by yaw
                cos_a, sin_a = np.cos(yaw), np.sin(yaw)
                offsets = [(-half, -half), (half, -half), (half, half), (-half, half)]
                corners = []
                for dx, dy in offsets:
                    wx = cx + cos_a * dx - sin_a * dy
                    wy = cy + sin_a * dx + cos_a * dy
                    corners.append(w2p(wx, wy))
                pts = np.array(corners, dtype=np.int32)
                cv2.fillPoly(canvas, [pts], color)

            # Center dot
            cp = w2p(obj.center_xyz[0], obj.center_xyz[1])
            cv2.circle(canvas, cp, 3, (255, 255, 255), -1)

            # Label
            label = obj.obj_type.name.replace('_BLOCK', '')
            # cv2.putText(canvas, label, (cp[0] + 5, cp[1] - 5),
            #             cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 1)
            cv2.putText(
                canvas, 
                f"({obj.center_xyz[0]:.2f}, {obj.center_xyz[1]:.2f}), {np.degrees(obj.angle):.1f} deg", 
                (cp[0] - 60, cp[1] - 20),      # Location
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,                     # fontScale
                (255, 0, 0), 
                3,                       # thickness
                cv2.LINE_AA
            )

        return canvas

    def detect(self) -> list[Object]:
        """
        Detect stable objects from the buffer.
        Uses temporal smoothing and stability thresholds.
        Returns the top 7 most stable objects per type.
        """
        t = self.get_t()

        detected_objects: list[Object] = []

        for obj_type, b_objs in self.object_buffer.items():
            label_to_buffered = defaultdict(list)
            for b_obj in b_objs:
                if b_obj.obj_label is not None:
                    label_to_buffered[b_obj.obj_label].append(b_obj)

            # Store candidates for this specific type to rank them later
            type_candidates = []

            for label, l_objs in label_to_buffered.items():
                # 1. Sort by time to ensure consecutive processing works correctly
                l_objs.sort(key=lambda x: x.t)

                # 2. Compute Smoothed "Moving Averages" for every point
                smoothed_pos = []
                smoothed_angle = []

                for i, current_obj in enumerate(l_objs):
                    # Find all objects within the time window [t_current - window, t_current]
                    window_objs = [
                        o for o in l_objs
                        if current_obj.t - self.smoothing_window_duration <= o.t <= current_obj.t
                    ]

                    # --- Average Position ---
                    avg_xyz = np.mean([o.center_xyz for o in window_objs], axis=0)
                    smoothed_pos.append(avg_xyz)

                    # --- Average Angle ---
                    def average_square_angles_rad(angles_rad: np.ndarray, threshold=0.5):
                        angles = np.asarray(angles_rad, dtype=float)
                        x = np.mean(np.cos(angles * 4))
                        y = np.mean(np.sin(angles * 4))
                        # Reject unreliable calculations where data is too noisy
                        # r = np.hypot(x, y)
                        # if r < threshold:
                        #     return np.nan
                        mean_mapped_angle = np.arctan2(y, x)
                        mean_angle = mean_mapped_angle / 4.0
                        return mean_angle % (np.pi / 2.0)
                        
                    valid_angles = [o.angle for o in window_objs if o.angle is not None]
                    # sum_angle = np.sum(valid_angles)
                    # avg_angle = sum_angle / len(valid_angles)
                    avg_angle = average_square_angles_rad(valid_angles)
                    smoothed_angle.append(avg_angle)

                # 3. Calculate Displacement between Consecutive Smoothed Points
                pos_displacement = 0.0
                angle_displacement = 0.0

                for i in range(1, len(l_objs)):
                    # Position Distance
                    pos_displacement += np.linalg.norm(
                        smoothed_pos[i] - smoothed_pos[i-1]
                    )

                    # Angle Distance
                    if smoothed_angle[i] is not None and smoothed_angle[i-1] is not None:
                        angle_displacement += np.linalg.norm(
                            smoothed_angle[i] - smoothed_angle[i-1]
                        )

                # 4. Check Presence / Time Gaps
                is_present = True

                # Check A: Has it been seen recently?
                if t - l_objs[-1].t >= self.presence_duration_threshold:
                    is_present = False

                # Check B: Are there gaps within the buffer?
                if is_present:
                    for i in range(1, len(l_objs)):
                        dt = l_objs[i].t - l_objs[i - 1].t
                        if dt > self.absence_duration_tolerance:
                            is_present = False
                            break

                # 5. Final Threshold Check
                pos_disp_check = pos_displacement < self.stability_thresholds[obj_type]['position']
                angle_disp_check = angle_displacement < self.stability_thresholds[obj_type]['angle']

                if pos_disp_check and angle_disp_check and is_present:
                    # Try contour intersection for tighter bounds
                    # intersect_result = self._intersect_corners(l_objs)
                    intersect_result = None # NOTE: intersect method seems to be worse though high-level idea probably has merit
                    if intersect_result is not None:
                        center_xyz, angle, corner_xys = intersect_result
                    else:
                        center_xyz = tuple(smoothed_pos[-1])
                        angle = smoothed_angle[-1]
                        corner_xys = None
                    
                    detected_obj = Object(
                        t=l_objs[-1].t,
                        frame_idx=l_objs[-1].frame_idx,
                        obj_type=obj_type,
                        center_xyz=center_xyz,
                        angle=angle,
                        corner_xys=corner_xys,
                    )

                    type_candidates.append({
                        'obj': detected_obj,
                        'displacement': pos_displacement
                    })

            # --- 6. Ranking and Slicing (Top 7) ---
            # Sort by displacement ascending (lowest displacement = most stable)
            type_candidates.sort(key=lambda x: x['displacement'])
            
            # Select the top max_items and add to the final list
            max_items = self.clustering_settings[obj_type]['max_items']
            for candidate in type_candidates[:max_items]:
                detected_objects.append(candidate['obj'])

        return detected_objects

    def process_contours(self, objects: list[Object]) -> list[Object]:
        """
        Full processing pipeline: update buffers, cluster, detect.

        Args:
            objects: New objects from current frame

        Returns:
            List of detected stable objects
        """
        # Update buffer with new objects
        self.update_buffers(objects)

        # Cluster buffered objects
        for obj_type in ObjectType:
            self.cluster_buffered_objects(obj_type)

        # Detect stable objects
        return self.detect()

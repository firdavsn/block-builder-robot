"""
Processing module for brain node.
Handles buffering, clustering, and detection of objects.
"""

import numpy as np
from collections import defaultdict
from sklearn.cluster import DBSCAN

from legobuilder.schemas import ObjectType, Object

from legobuilder.config import (
    BUFFER_DURATION,
    CLUSTERING_SETTINGS,
    STABILITY_THRESHOLDS,
    PRESENCE_DURATION_THRESHOLD,
    ABSENCE_DURATION_TOLERANCE,
    SMOOTHING_WINDOW_DURATION,
)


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
                    if current_obj.quaternion is not None:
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

                # 3. Calculate Displacement between Consecutive Smoothed Points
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
                q_disp_check = quaternion_displacement < self.stability_thresholds[obj_type]['quaternion']

                if pos_disp_check and q_disp_check and is_present:
                    # Create a new Object instance for the detected object with averaged position and quaternion
                    detected_obj = Object(
                        t=l_objs[-1].t,
                        frame_idx=l_objs[-1].frame_idx,
                        obj_type=obj_type,
                        center_xyz=tuple(smoothed_pos[-1]),
                        quaternion=l_objs[-1].quaternion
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

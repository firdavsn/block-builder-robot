"""
Planning module for brain node.
Handles trajectory planning and waypoint generation.
"""

import numpy as np
from math import sqrt
from copy import deepcopy

from legobuilder.schemas import ObjectType, Object
from legobuilder.kinematics.trajectory import TrajectoryState, P_OR_Q

from legobuilder.config import (
    Q_READY,
    DURATION,
    ARC_HEIGHT,
    ARC_SPEED,
    BLOCK_DIMS,
    DISK_DIMS,
    STRIP_DIMS,
    OUTER_RADIUS,
    INNER_RADIUS,
    BASE_MOTOR_POS,
)


def compute_passthrough_velocity(current_p: np.ndarray, next_p: np.ndarray, magnitude: float) -> np.ndarray:
    """Compute velocity vector to smoothly transition to next waypoint."""
    if magnitude <= 0:
        return np.zeros(3)
    direction = next_p - current_p
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        return np.zeros(3)
    return direction / norm * magnitude


def is_point_reachable(p: np.ndarray) -> bool:
    """Check if a point is within the robot's reachable workspace."""
    p_rel = p - BASE_MOTOR_POS

    # Only care about table XY reachability
    r_xy = sqrt(p_rel[0]**2 + p_rel[1]**2)
    if r_xy > OUTER_RADIUS or r_xy < INNER_RADIUS or p[0] <= 0 or p[1] <= 0 or p[2] < 0:
        return False
    return True


def apply_quaternion(
    pos: tuple[float, float, float],
    quaternion: tuple[float, float, float, float]
) -> tuple[float, float, float]:
    """Rotate a position vector by a quaternion."""
    p = np.array([pos[0], pos[1], pos[2], 0.0])
    q = np.array([quaternion[0], quaternion[1], quaternion[2], quaternion[3]])
    q_conj = np.array([-quaternion[0], -quaternion[1], -quaternion[2], quaternion[3]])

    def quat_mult(q1, q2):
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        return np.array([
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        ])

    qp = quat_mult(q, p)
    p_applied = quat_mult(qp, q_conj)

    return (p_applied[0], p_applied[1], p_applied[2])


class TrajectoryPlanner:
    """
    Plans trajectories for detected objects.
    Creates TrajectoryState sequences for robot manipulation.
    """

    def __init__(self, logger):
        """
        Args:
            logger: ROS logger for logging messages
        """
        self.logger = logger

    def _get_first_position(self, obj: Object) -> np.ndarray:
        """Get the first touch position for an object."""
        if obj.obj_type.is_block():
            return np.array([obj.center_xyz[0], obj.center_xyz[1], BLOCK_DIMS['thickness'] + 0.05])
        elif obj.obj_type == ObjectType.DISK:
            return np.array([obj.center_xyz[0], obj.center_xyz[1], DISK_DIMS['thickness'] + 0.05])
        elif obj.obj_type == ObjectType.STRIP:
            cnt = np.array([obj.center_xyz[0], obj.center_xyz[1], 0])
            quat = obj.quaternion
            above_v = (0, STRIP_DIMS['width']/2 + 0.02, 0)
            return cnt + np.array(apply_quaternion(above_v, quat))
        return None

    def _get_last_position(self, obj: Object) -> np.ndarray:
        """Get the last touch position for an object."""
        if obj.obj_type.is_block():
            return np.array([obj.center_xyz[0], obj.center_xyz[1], BLOCK_DIMS['thickness']])
        elif obj.obj_type == ObjectType.DISK:
            return np.array([obj.center_xyz[0], obj.center_xyz[1], DISK_DIMS['thickness']])
        elif obj.obj_type == ObjectType.STRIP:
            cnt = np.array([obj.center_xyz[0], obj.center_xyz[1], 0])
            quat = obj.quaternion
            below_v = (0, -(STRIP_DIMS['width']/2 + 0.02), 0)
            return cnt + np.array(apply_quaternion(below_v, quat))
        return None

    def _get_midpoint_state(
        self,
        curr_p: np.ndarray,
        next_p: np.ndarray,
        height: float,
        speed: float
    ) -> TrajectoryState:
        """Create a midpoint waypoint for smooth transitions between objects."""
        mid_p = (curr_p + next_p) / 2
        mid_p[2] = height
        pd = compute_passthrough_velocity(mid_p, next_p, speed) if next_p is not None else None
        midpoint = TrajectoryState(
            p=mid_p,
            pd=pd,
            min_duration=DURATION/2,
            delay_after=0.0,
            mode=P_OR_Q.P,
        )
        return midpoint

    def plan_trajectory(self, detected_objects: list[Object]) -> list[TrajectoryState]:
        """
        Plan a trajectory to interact with detected objects.

        Args:
            detected_objects: List of detected Object instances

        Returns:
            List of TrajectoryState instances
        """
        if not detected_objects:
            return []

        states_to_add = []
        ready_state = TrajectoryState(
            q=Q_READY.copy(),
            min_duration=DURATION,
            mode=P_OR_Q.Q,
        )

        num_objs = len(detected_objects)
        for obj_idx, obj in enumerate(detected_objects):
            blocks = {}
            
            if obj.obj_type.is_block():
                x, y, z = obj.center_xyz[0], obj.center_xyz[1], BLOCK_DIMS['thickness']
                self.logger.info(f"Planning trajectory for block at {x:.3f}, {y:.3f}, {z:.3f}")

                if not is_point_reachable(np.array([x, y, z])):
                    self.logger.info("Block is not reachable, ignoring.")
                    continue

                # First go to a position 5cm above the disk
                approach_height = z + 0.05
                p_approach = np.array([x, y, approach_height])
                p_touch = np.array([x, y, z])
                block_approach = TrajectoryState(
                    p=p_approach,
                    pd=compute_passthrough_velocity(p_approach, p_touch, magnitude=0.05),
                    min_duration=DURATION/2,
                    mode=P_OR_Q.P,
                )
                # Then descend to touch the disk
                block_touch = TrajectoryState(
                    p=p_touch,
                    min_duration=DURATION/4,
                    delay_after=1.0,
                    mode=P_OR_Q.P,
                )
                states_to_add.append(block_approach)
                states_to_add.append(block_touch)
                
            elif obj.obj_type == ObjectType.DISK:
                x, y, z = obj.center_xyz[0], obj.center_xyz[1], DISK_DIMS['thickness']
                self.logger.info(f"Planning trajectory for disk at {x:.3f}, {y:.3f}, {z:.3f}")

                if not is_point_reachable(np.array([x, y, z])):
                    self.logger.info("Disk point is not reachable, ignoring.")
                    continue

                # First go to a position 5cm above the disk
                approach_height = z + 0.05
                p_approach = np.array([x, y, approach_height])
                p_touch = np.array([x, y, z])
                disk_approach = TrajectoryState(
                    p=p_approach,
                    pd=compute_passthrough_velocity(p_approach, p_touch, magnitude=0.05),
                    min_duration=DURATION/2,
                    mode=P_OR_Q.P,
                )
                # Then descend to touch the disk
                disk_touch = TrajectoryState(
                    p=p_touch,
                    min_duration=DURATION/4,
                    delay_after=1.0,
                    mode=P_OR_Q.P,
                )
                states_to_add.append(disk_approach)
                states_to_add.append(disk_touch)

            elif obj.obj_type == ObjectType.STRIP:
                cnt_x = obj.center_xyz[0]
                cnt_y = obj.center_xyz[1]
                cnt_z = 0
                cnt = np.array([cnt_x, cnt_y, cnt_z])
                quaternion = obj.quaternion
                self.logger.info(f"Planning trajectory for strip at {cnt_x:.3f}, {cnt_y:.3f}, {cnt_z:.3f}")

                above_strip_v = (0, STRIP_DIMS['width']/2 + 0.02, 0)
                below_strip_v = (0, -(STRIP_DIMS['width']/2 + 0.02), 0)
                above_strip_p = apply_quaternion(above_strip_v, quaternion)
                below_strip_p = apply_quaternion(below_strip_v, quaternion)

                p_above = cnt + np.array(above_strip_p)
                p_center = cnt + np.array([0, 0, 0.05])
                p_below = cnt + np.array(below_strip_p)

                if not is_point_reachable(p_above) or not is_point_reachable(p_below):
                    self.logger.info("Strip points are not reachable, ignoring.")
                    continue

                dur_center = 2.0
                dur_below = 2.0

                strip_touch_above = TrajectoryState(
                    p=p_above,
                    min_duration=DURATION/2,
                    mode=P_OR_Q.P,
                )
                strip_touch_center = TrajectoryState(
                    p=p_center,
                    pd=compute_passthrough_velocity(p_center, p_below, magnitude=0.05),
                    min_duration=dur_center,
                    mode=P_OR_Q.P,
                )
                strip_touch_below = TrajectoryState(
                    p=p_below,
                    min_duration=dur_below,
                    mode=P_OR_Q.P,
                )
                states_to_add.extend([strip_touch_above, strip_touch_center, strip_touch_below])

            # Add midpoint state between objects
            if obj_idx != num_objs - 1:
                next_obj = detected_objects[obj_idx + 1]
                curr_last_p = self._get_last_position(obj)
                next_first_p = self._get_first_position(next_obj)
                if curr_last_p is not None and next_first_p is not None:
                    midpoint_state = self._get_midpoint_state(
                        curr_p=curr_last_p,
                        next_p=next_first_p,
                        height=ARC_HEIGHT,
                        speed=ARC_SPEED,
                    )
                    states_to_add.append(midpoint_state)
            else:
                # Return to ready position after last object
                states_to_add.append(deepcopy(ready_state))

        return states_to_add

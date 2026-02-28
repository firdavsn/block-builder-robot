"""
Brain processor module.
Handles the core processing pipeline: contour conversion, object detection,
trajectory planning, and kinematic computations.
"""

import numpy as np

from legobuilder_interfaces.msg import ContourInfoMsg

from legobuilder.schemas import ObjectType, Object
from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.kinematics.kinematic_chain import NRIKinConfig

from legobuilder.brain.object_proc import ObjectProcessor
from legobuilder.brain.planning import TrajectoryPlanner


class BrainProcessor:
    """
    Encapsulates the brain's processing logic.
    Handles contour conversion, object processing, trajectory planning,
    and kinematic computations.
    """

    def __init__(self, logger, get_t_func, block_manipulator):
        """
        Args:
            logger: ROS logger for logging messages
            get_t_func: Function that returns current time in seconds
            block_manipulator: BlockManipulator instance for kinematics
        """
        self.logger = logger
        self.get_t = get_t_func
        self.block_manipulator = block_manipulator

        # Initialize sub-processors
        self.object_processor = ObjectProcessor(logger, get_t_func)
        self.planner = TrajectoryPlanner(logger)

    def _color_to_object_type(self, color):
        """Helper function to convert contour color to ObjectType."""
        if color == ContourInfoMsg.YELLOW:
            return ObjectType.YELLOW_BLOCK
        elif color == ContourInfoMsg.BLUE:
            return ObjectType.BLUE_BLOCK
        elif color == ContourInfoMsg.GREEN:
            return ObjectType.GREEN_BLOCK
        elif color == ContourInfoMsg.RED:
            return ObjectType.RED_BLOCK
        else:
            return None

    def convert_contour_msgs_to_objects(
        self,
        contour_msgs: list[ContourInfoMsg]
    ) -> list[Object]:
        """
        Convert ROS ContourInfoMsg list to internal Object list.

        Args:
            contour_msgs: List of ContourInfoMsg from detector

        Returns:
            List of Object instances
        """
        objects = []
        t_now = self.get_t()
        for msg in contour_msgs:
            if msg.shape_type == ContourInfoMsg.CIRCLE:
                obj = Object(
                    t=t_now,
                    frame_idx=msg.frame_idx,
                    obj_type=ObjectType.DISK,
                    center_xyz=(msg.center_x, msg.center_y, 0.0),
                )
            elif msg.shape_type == ContourInfoMsg.RECTANGLE:
                obj_type = self._color_to_object_type(msg.color)
                if obj_type is None:
                    continue
                obj = Object(
                    t=t_now,
                    frame_idx=msg.frame_idx,
                    obj_type=obj_type,
                    center_xyz=(msg.center_x, msg.center_y, 0.0),
                    quaternion=(msg.quaternion.x, msg.quaternion.y, msg.quaternion.z, msg.quaternion.w),
                )
            else:
                continue
            objects.append(obj)
        return objects

    def process_objects(self, objects: list[Object]) -> list[Object]:
        """
        Process objects through the detection pipeline.

        Args:
            objects: Raw objects from contour conversion

        Returns:
            List of detected stable objects
        """
        return self.object_processor.process_contours(objects)

    def plan_trajectory(self, detected_objects: list[Object]) -> list[TrajectoryState]:
        """
        Plan trajectory for detected objects.

        Args:
            detected_objects: List of stable detected objects

        Returns:
            List of TrajectoryState for robot execution
        """
        return self.planner.plan_trajectory(detected_objects)

    def compute_kinematics(
        self,
        trajectory_states: list[TrajectoryState]
    ) -> list[TrajectoryState]:
        """
        Compute IK for P-mode states and FK for Q-mode states.
        Also converts velocities as needed.

        Args:
            trajectory_states: List of trajectory states with positions/angles

        Returns:
            Same list with q, p, qd fields populated
        """
        if not trajectory_states:
            return []
        
        # prev_state = trajectory_states[0]
        for i, state in enumerate(trajectory_states):
            
            manipulator_state = state.final_state
            if manipulator_state.q is None:
                # Compute IK to get q for desired p and o
                q, qd = self.block_manipulator.ikin(manipulator_state)
                manipulator_state.q = q
            
            # Convert velocity if needed
            if manipulator_state.v is not None and manipulator_state.qd is None:
                # Convert pd to qd using the Jacobian
                _, Jv, Jw = self.block_manipulator.fkin(manipulator_state.q)
                qd = np.linalg.pinv(Jv) @ manipulator_state.v
                manipulator_state.qd = qd
            prev_state = state

        return trajectory_states

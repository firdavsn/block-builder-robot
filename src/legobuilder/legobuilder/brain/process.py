"""
Brain processor module.
Handles the core processing pipeline: contour conversion, object detection,
trajectory planning, and kinematic computations.
"""

import numpy as np

from legobuilder_interfaces.msg import ContourInfoMsg

from legobuilder.schemas import ObjectType, Object
from legobuilder.kinematics.trajectory import TrajectoryState, P_OR_Q
from legobuilder.kinematics.kinematic_chain import NRIKinConfig

from legobuilder.brain.object_proc import ObjectProcessor
from legobuilder.brain.planning import TrajectoryPlanner


class BrainProcessor:
    """
    Encapsulates the brain's processing logic.
    Handles contour conversion, object processing, trajectory planning,
    and kinematic computations.
    """

    def __init__(self, logger, get_t_func, chain):
        """
        Args:
            logger: ROS logger for logging messages
            get_t_func: Function that returns current time in seconds
            chain: KinematicChain instance for kinematics
        """
        self.logger = logger
        self.get_t = get_t_func
        self.chain = chain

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
        for state in trajectory_states:
            if state.mode == P_OR_Q.P and state.q is None:
                state.q = self.chain.ikin(NRIKinConfig(p_desired=state.p))[0]
                # Also compute p from q if needed
                if state.p is None and state.q is not None:
                    state.p = self.chain.fkin(state.q)[0]
            elif state.mode == P_OR_Q.Q and state.p is None and state.q is not None:
                state.p = self.chain.fkin(state.q)[0]

            # Convert velocity if needed
            if state.pd is not None and state.qd is None and state.q is not None:
                _, _, Jv, _ = self.chain.fkin(state.q)
                state.qd = np.linalg.pinv(Jv) @ state.pd
            elif state.qd is None:
                state.qd = np.zeros(3)

        return trajectory_states

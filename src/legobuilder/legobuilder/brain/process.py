"""
Brain processor module.
Handles the core processing pipeline: contour conversion and object detection.
"""

from legobuilder_interfaces.msg import ContourInfoMsg

from legobuilder.schemas import ObjectType, Object

from legobuilder.brain.object_proc import ObjectProcessor


class BrainProcessor:
    """
    Encapsulates the brain's processing logic.
    Handles contour conversion and object processing.
    """

    def __init__(self, logger, get_t_func):
        """
        Args:
            logger: ROS logger for logging messages
            get_t_func: Function that returns current time in seconds
        """
        self.logger = logger
        self.get_t = get_t_func

        self.object_processor = ObjectProcessor(logger, get_t_func)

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
            elif msg.shape_type in {ContourInfoMsg.RECTANGLE, ContourInfoMsg.SQUARE}:
                obj_type = self._color_to_object_type(msg.color)
                if obj_type is None:
                    continue
                corner_xys = None
                if len(msg.corner_world_xs) == 4:
                    corner_xys = list(zip(msg.corner_world_xs, msg.corner_world_ys))
                obj = Object(
                    t=t_now,
                    frame_idx=msg.frame_idx,
                    obj_type=obj_type,
                    center_xyz=(msg.center_x, msg.center_y, 0.0),
                    quaternion=(msg.quaternion.x, msg.quaternion.y, msg.quaternion.z, msg.quaternion.w),
                    angle=msg.angle,
                    corner_xys=corner_xys,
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

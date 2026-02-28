"""Brain processor module.

Thin coordination layer that converts ROS contour messages to domain
objects and delegates to ObjectProcessor for buffering, clustering,
and stability detection.
"""

from legobuilder_interfaces.msg import ContourInfoMsg

from legobuilder.schemas import ObjectType, Object

from legobuilder.brain.object_proc import ObjectProcessor


class BrainProcessor:
    """Convert contour messages to domain objects and run detection pipeline.

    Attributes
    ----------
    logger
        ROS logger instance.
    get_t : callable
        Returns current time in seconds since node start.
    object_processor : ObjectProcessor
        Handles buffering, DBSCAN clustering, and temporal stability.
    """

    def __init__(self, logger, get_t_func):
        """Initialize the brain processor.

        Arguments
        ---------
        logger
            ROS logger for logging messages.
        get_t_func : callable
            Function that returns current time in seconds.
        """
        self.logger = logger
        self.get_t = get_t_func

        self.object_processor = ObjectProcessor(logger, get_t_func)

    # ── Public API ────────────────────────────────────────────────────

    def convert_contour_msgs_to_objects(
        self,
        contour_msgs: list[ContourInfoMsg]
    ) -> list[Object]:
        """Convert ROS ContourInfoMsg list to internal Object list.

        Arguments
        ---------
        contour_msgs : list[ContourInfoMsg]
            Raw contour messages from the detector node.

        Returns
        -------
        list[Object]
            Domain objects with world-frame positions and types.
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
                    quaternion=(
                        msg.quaternion.x, msg.quaternion.y,
                        msg.quaternion.z, msg.quaternion.w,
                    ),
                    angle=msg.angle,
                    corner_xys=corner_xys,
                )
            else:
                continue
            objects.append(obj)
        return objects

    def process_objects(self, objects: list[Object]) -> list[Object]:
        """Run objects through the full detection pipeline.

        Arguments
        ---------
        objects : list[Object]
            Raw objects from contour conversion.

        Returns
        -------
        list[Object]
            Stable, deduplicated objects ready for downstream use.
        """
        return self.object_processor.process_contours(objects)

    # ── Private helpers ───────────────────────────────────────────────

    def _color_to_object_type(self, color):
        """Map a ContourInfoMsg color constant to an ObjectType enum value.

        Returns None for unrecognized colors.
        """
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

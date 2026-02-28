"""
Structure build planner.
Plans pick-and-place trajectories to move blocks from a pile onto color-matched structures.
"""

import numpy as np
from math import pi, atan2

from legobuilder.schemas import ObjectType, Object
from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.kinematics.block_manipulator import ManipulatorState
from legobuilder.brain.block_structure import BlockStructure

from legobuilder.config import (
    Q_READY,
    JOINT_NAMES,
    BLOCK_DIMS,
)


class StructureBuildPlanner:
    """
    Plans pick-and-place trajectories for building block structures.
    Takes a single detected block and a dict of color-matched structures,
    and returns the trajectory states to pick the block and place it on top
    of the matching structure.
    """

    APPROACH_HEIGHT = 0.2   # meters above target for approach/retreat
    PICK_Z = BLOCK_DIMS['thickness'] / 2  # z for grasping block on table (~0.017m)
    PICK_TILT = -pi          # gripper pointing straight down
    PICK_DURATION = 3.0      # seconds for pick motions
    PLACE_DURATION = 3.0     # seconds for place motions
    GRIPPER_DELAY = 0.5      # seconds delay for gripper open/close

    def __init__(self, logger):
        self.logger = logger

    def plan_pick_and_place(
        self,
        obj: Object,
        structures: dict[ObjectType, BlockStructure],
    ) -> list[TrajectoryState]:
        """
        Plan a pick-and-place trajectory for a single block.

        Args:
            obj: Detected block object (from the pile)
            structures: Dict mapping ObjectType to its BlockStructure

        Returns:
            List of 9 TrajectoryStates (pick sequence + place sequence + ready),
            or empty list if no matching structure exists.
        """
        structure = structures.get(obj.obj_type)
        if structure is None:
            self.logger.info(f"No structure for {obj.obj_type.name}, skipping")
            return []

        # --- Pick position ---
        x, y = obj.center_xyz[0], obj.center_xyz[1]
        p_pick = np.array([x, y, self.PICK_Z])

        # Roll from block quaternion
        if obj.quaternion is not None:
            qx, qy, qz, qw = obj.quaternion
            roll = atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        else:
            roll = 0.0
        pick_o = np.array([self.PICK_TILT, roll])

        # --- Place position ---
        layer = structure.get_height(0, 0)
        p_place = structure.get_world_position(0, 0, layer-1)
        self.logger.info(f"Planning place at layer {layer} -> world pos {p_place}")
        place_o = np.array([self.PICK_TILT, structure.roll])

        self.logger.info(
            f"Planning pick ({x:.3f}, {y:.3f}) -> place {obj.obj_type.name} "
            f"structure layer {layer} at ({p_place[0]:.3f}, {p_place[1]:.3f}, {p_place[2]:.3f})"
        )

        # --- Build trajectory ---
        states = [
            # 1. Approach above block
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=pick_o,
                    gripper_open=True,
                ),
                min_duration=self.PICK_DURATION,
            ),
            # 2. Descend to block
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=pick_o,
                    gripper_open=True,
                ),
                min_duration=self.PICK_DURATION / 2,
            ),
            # 3. Grasp
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=pick_o,
                    gripper_open=False,
                ),
                min_duration=self.GRIPPER_DELAY,
                delay_before=self.GRIPPER_DELAY,
            ),
            # 4. Lift
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=pick_o,
                    gripper_open=False,
                ),
                min_duration=self.PICK_DURATION / 2,
            ),
            # 5. Approach above structure
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_place + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=place_o,
                    gripper_open=False,
                ),
                min_duration=self.PLACE_DURATION,
            ),
            # 6. Descend to place
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_place.copy(),
                    o=place_o,
                    gripper_open=False,
                ),
                min_duration=self.PLACE_DURATION / 2,
            ),
            # 7. Release
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_place.copy(),
                    o=place_o,
                    gripper_open=True,
                ),
                min_duration=self.GRIPPER_DELAY,
                delay_before=self.GRIPPER_DELAY,
            ),
            # 8. Retreat upward
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_place + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=place_o,
                    gripper_open=True,
                ),
                min_duration=self.PLACE_DURATION / 2,
            ),
            # 9. Return to ready
            TrajectoryState(
                final_state=ManipulatorState(
                    q=Q_READY.copy(),
                    qd=np.zeros(len(JOINT_NAMES)),
                ),
                min_duration=self.PICK_DURATION,
            ),
        ]

        return states

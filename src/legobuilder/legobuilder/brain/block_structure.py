"""3D grid model for block structure assembly and trajectory planning.

Represents a discrete (row, col, layer) grid of magnetic cubic blocks and
provides methods for planning grasp, approach, and placement trajectories.
Used by BuildPipeline to coordinate the 3-phase build state machine.
"""

import numpy as np
import json
from collections import deque
from math import atan2, pi


from legobuilder.schemas import ObjectType, Object, Color
from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.kinematics.block_manipulator import ManipulatorState

from math import sqrt

from legobuilder.config import (
    Q_READY,
    JOINT_NAMES,
    BLOCK_DIMS,
    OUTER_RADIUS,
    INNER_RADIUS,
    BASE_MOTOR_POS,
)


def is_point_reachable(p: np.ndarray) -> bool:
    """Check if a point is within the robot's reachable workspace.

    Tests radial distance from the base motor against inner/outer
    radius limits and rejects points in the negative-x, negative-y,
    or below-ground half-spaces.

    Arguments
    ---------
    p : np.ndarray
        3D world position [x, y, z].

    Returns
    -------
    bool
        True if the point is reachable.
    """
    p_rel = p - BASE_MOTOR_POS
    r_xy = sqrt(p_rel[0]**2 + p_rel[1]**2)
    if (r_xy > OUTER_RADIUS or r_xy < INNER_RADIUS
            or p[0] <= 0 or p[1] <= 0 or p[2] < 0):
        return False
    return True


class BlockStructure:
    """3D grid of magnetic cubic blocks for structure assembly.

    Tracks block positions in a discrete (row, col, layer) grid and
    provides methods for planning grasp, approach, and placement
    trajectories.  The grid stores ObjectType.value ints
    (0 = empty) and supports 6-connected adjacency.

    Attributes
    ----------
    block_grid : np.ndarray
        3D int array (length x width x height).  Non-zero values
        are ObjectType enum values indicating block color.
    placed_grid : np.ndarray
        Same shape as block_grid.  Tracks which blocks the robot
        has physically placed (vs. pre-loaded from JSON).
    origin : np.ndarray
        World XYZ position of the grid's (0, 0, 0) corner.
    roll : float
        Structure rotation in radians about the Z axis.
    blocks_to_place : deque
        Queue of (row, col, layer) tuples for the robot to place.
    logger
        ROS logger instance.
    """

    # Approach/retreat clearance above the target cell (meters)
    APPROACH_HEIGHT = 0.1
    # Magnitude of the lateral approach offset (meters)
    APPROACH_VECTOR_MAGNITUDE = 0.1
    # Grasp height: 3/4 of block thickness above the table (~0.017 m)
    PICK_Z = 3 * BLOCK_DIMS['thickness'] / 4
    PICK_TILT = -pi          # gripper pointing straight down
    PICK_DURATION = 3.0      # seconds for pick motions
    PLACE_DURATION = 3.0     # seconds for place motions
    GRIPPER_DELAY = 0.5      # seconds delay for gripper open/close

    BLOCK_SIZE_INCHES = 1.34
    BLOCK_SIZE_M = 1.34 * 0.0254  # 0.034036 m

    # ── Lifecycle ─────────────────────────────────────────────────────

    def __init__(
        self,
        logger,
        max_length: int = 8,
        max_width: int = 8,
        max_height: int = 8,
        origin: np.ndarray = np.zeros(3),
        roll: float = 0.0,
    ):
        """Initialize an empty block structure grid.

        Arguments
        ---------
        logger
            ROS logger instance.
        max_length : int
            Grid extent along the row axis.
        max_width : int
            Grid extent along the column axis.
        max_height : int
            Grid extent along the layer axis.
        origin : np.ndarray
            World XYZ of the grid origin.
        roll : float
            Structure rotation about Z (radians).
        """
        self.block_grid = np.zeros(
            (max_length, max_width, max_height), dtype=int,
        )
        self.origin = np.array(origin, dtype=float)
        self.roll = roll
        self.blocks_to_place = deque()
        self.logger = logger
        self.placed_grid = np.zeros_like(self.block_grid, dtype=int)

    @classmethod
    def from_json(cls, filename: str, origin: np.ndarray, roll: float, logger):
        """Parse a JSON assembly file and return a BlockStructure.

        The JSON blocks array defines the placement order the robot
        will follow.

        Arguments
        ---------
        filename : str
            Path to JSON file containing a list of block placements.
        origin : np.ndarray
            World XYZ of the grid origin.
        roll : float
            Structure rotation about Z (radians).
        logger
            ROS logger instance.

        Returns
        -------
        BlockStructure
            Populated grid with blocks_to_place queue set.
        """
        with open(filename, 'r') as f:
            data = json.load(f)

        metadata = data.get("metadata", None)
        grid_size = metadata.get("gridSize", None) if metadata else None
        if not grid_size or len(grid_size) != 3:
            raise ValueError(
                "JSON metadata must contain 'gridSize' with 3 integers"
            )

        max_length = grid_size.get('length', None)
        max_width = grid_size.get('width', None)
        max_height = grid_size.get('height', None)

        if not all(
            isinstance(x, int) and x > 0
            for x in [max_length, max_width, max_height]
        ):
            raise ValueError("Grid dimensions must be positive integers")

        structure = cls(
            logger=logger,
            max_length=max_length,
            max_width=max_width,
            max_height=max_height,
            origin=origin,
            roll=roll,
        )

        blocks = data.get("blocks", None)
        for block in blocks:
            pos = block.get("position", None)
            color = block.get("color", None)
            if pos is None or color is None:
                raise ValueError(
                    "Each block must have 'position' and 'color'"
                )
            x = pos.get("x", None)
            y = pos.get("y", None)
            z = pos.get("z", None)
            if x is None or y is None or z is None:
                raise ValueError(
                    "Block position must have 'x', 'y', and 'z'"
                )
            block_type = ObjectType.block_from_color(Color.from_str(color))
            structure.place_block(x, y, z, block_type)
            structure.blocks_to_place.append((x, y, z))
        return structure

    # ── Grid operations ───────────────────────────────────────────────

    def get_height(self, row: int, col: int) -> int:
        """Return the highest occupied layer + 1 at (row, col), or 0."""
        column = self.block_grid[row, col, :]
        nonzero = np.nonzero(column)[0]
        if len(nonzero) == 0:
            return 0
        return int(nonzero[-1]) + 1

    def has_neighbor(self, row: int, col: int, layer: int) -> bool:
        """Check if a cell has an adjacent occupied neighbor or is on ground."""
        if layer == 0:
            return True
        grid = self.block_grid
        for dr, dc, dl in [
            (1, 0, 0), (-1, 0, 0), (0, 1, 0),
            (0, -1, 0), (0, 0, 1), (0, 0, -1),
        ]:
            nr, nc, nl = row + dr, col + dc, layer + dl
            if nl == 0:
                return True  # ground surface counts as support
            if (0 <= nr < grid.shape[0]
                    and 0 <= nc < grid.shape[1]
                    and 0 <= nl < grid.shape[2]):
                if grid[nr, nc, nl] != 0:
                    return True
        return False

    def place_block(
        self, row: int, col: int, layer: int, block_type: ObjectType,
    ) -> None:
        """Place a block at (row, col, layer).

        Validates bounds, emptiness, block type, and 6-connected
        adjacency before writing to the grid.
        """
        grid = self.block_grid
        if not (0 <= row < grid.shape[0]
                and 0 <= col < grid.shape[1]
                and 0 <= layer < grid.shape[2]):
            raise ValueError(
                f"Position ({row}, {col}, {layer}) "
                f"out of bounds {grid.shape}"
            )
        if grid[row, col, layer] != 0:
            raise ValueError(
                f"Cell ({row}, {col}, {layer}) is already occupied"
            )
        if not block_type.is_block():
            raise ValueError(f"{block_type} is not a block type")
        if not self.has_neighbor(row, col, layer):
            raise ValueError(
                f"No adjacent neighbor at ({row}, {col}, {layer})"
            )
        grid[row, col, layer] = block_type.value

    def place_top_block(
        self, row: int, col: int, block_type: ObjectType,
    ) -> int:
        """Place a block on top of the column at (row, col).

        Returns
        -------
        int
            The layer index where the block was placed.
        """
        layer = self.get_height(row, col)
        if layer >= self.block_grid.shape[2]:
            raise ValueError(f"Column ({row}, {col}) is full")
        self.place_block(row, col, layer, block_type)
        return layer

    def get_block(self, row: int, col: int, layer: int):
        """Return ObjectType at (row, col, layer), or None if empty."""
        val = self.block_grid[row, col, layer]
        if val == 0:
            return None
        return ObjectType(val)

    def remove_block(self, row: int, col: int, layer: int) -> ObjectType:
        """Remove and return the block at (row, col, layer)."""
        val = self.block_grid[row, col, layer]
        if val == 0:
            raise ValueError(
                f"Cell ({row}, {col}, {layer}) is empty"
            )
        self.block_grid[row, col, layer] = 0
        return ObjectType(val)

    def get_world_position(
        self, row: int, col: int, layer: int,
    ) -> np.ndarray:
        """Convert grid (row, col, layer) to world XYZ (cell center).

        Applies the structure's origin offset and yaw rotation.
        """
        s = self.BLOCK_SIZE_M
        # col -> local X, row -> local Y
        dx = col * s + s / 2
        dy = row * s + s / 2
        c, sn = np.cos(self.roll), np.sin(self.roll)
        return np.array([
            self.origin[0] + c * dx - sn * dy,
            self.origin[1] + sn * dx + c * dy,
            self.origin[2] + layer * s + (s / 2 - 0.01),
        ])

    def confirm_block_placed(self):
        """Mark the next queued block as physically placed.

        Pops the front of blocks_to_place and copies the
        corresponding value into placed_grid.
        """
        block_placed = self.blocks_to_place.popleft()
        self.placed_grid[block_placed] = self.block_grid[block_placed]

    # ── Approach and placement geometry ───────────────────────────────

    @staticmethod
    def _grip_check_roll(p: np.ndarray) -> float:
        """Task-space roll that aligns gripper perpendicular to the arm.

        Computes wrist_roll such that the gripper fingers are
        perpendicular to the radial direction from the base motor.
        The relationship is roll = -atan2(dy, dx) + pi/2 where
        (dx, dy) is the vector from the base motor to the target.

        Arguments
        ---------
        p : np.ndarray
            3D target position [x, y, z].

        Returns
        -------
        float
            Task-space roll angle (radians).
        """
        return (
            -atan2(p[1] - BASE_MOTOR_POS[1], p[0] - BASE_MOTOR_POS[0])
            + pi / 2
        )

    def compute_approach_vector(
        self, row: int, col: int, layer: int,
        magnitude: float = APPROACH_VECTOR_MAGNITUDE,
    ) -> np.ndarray:
        """Compute approach/retreat offset for placing at (row, col, layer).

        Finds the direction pointing away from all physically placed
        neighbors so the arm approaches from the side with the lowest
        collision risk.  The horizontal component is rotated by the
        structure's yaw angle.

        Direction examples (before scaling):
        - Stacking (neighbor below only)     -> [0, 0, 1] (straight up)
        - Side attach (neighbor to one side) -> [-1, 0, 0] (open side)
        - Stairway (below + one side)        -> [-0.7, 0, 0.7] (diagonal)

        Arguments
        ---------
        row : int
            Grid row index.
        col : int
            Grid column index.
        layer : int
            Grid layer index.
        magnitude : float
            Length of the approach vector (meters).

        Returns
        -------
        np.ndarray
            3D approach offset in world coordinates.
        """
        grid = self.placed_grid

        # Grid offset (dr, dc, dl) -> world direction
        # row -> y,  col -> x,  layer -> z
        offsets = [
            ((1, 0, 0),  np.array([0.0,  1.0, 0.0])),   # row+  -> +y
            ((-1, 0, 0), np.array([0.0, -1.0, 0.0])),   # row-  -> -y
            ((0, 1, 0),  np.array([1.0,  0.0, 0.0])),   # col+  -> +x
            ((0, -1, 0), np.array([-1.0, 0.0, 0.0])),   # col-  -> -x
            ((0, 0, 1),  np.array([0.0,  0.0, 1.0])),   # layer+ -> +z
            ((0, 0, -1), np.array([0.0,  0.0, -1.0])),  # layer- -> -z
        ]

        toward = np.zeros(3)

        for (dr, dc, dl), world_dir in offsets:
            nr, nc, nl = row + dr, col + dc, layer + dl
            if nl < 0:
                toward += world_dir
                continue
            if (0 <= nr < grid.shape[0]
                    and 0 <= nc < grid.shape[1]
                    and 0 <= nl < grid.shape[2]):
                if grid[nr, nc, nl] != 0:
                    toward += world_dir

        away = -toward

        # Never approach from below
        away[2] = max(away[2], 0.0)

        if np.linalg.norm(away) < 1e-6:
            away = np.array([0.0, 0.0, 1.0])

        # Rotate horizontal component by structure yaw
        c, sn = np.cos(self.roll), np.sin(self.roll)
        ax, ay = away[0], away[1]
        away[0] = c * ax - sn * ay
        away[1] = sn * ax + c * ay

        approach_vec = (away / np.linalg.norm(away)) * magnitude

        self.logger.debug(
            f"compute_approach_vector({row},{col},{layer}): "
            f"toward={toward}, vec={approach_vec}"
        )

        return approach_vec

    def get_horizontal_mating_faces(
        self, row, col, layer,
    ) -> set:
        """Return horizontal directions with an occupied neighbor.

        Checks the four horizontal neighbors at the same layer and
        returns a set of direction strings for those that are occupied.

        Returns
        -------
        set of str
            Subset of {'row+', 'row-', 'col+', 'col-'}.
        """
        grid = self.block_grid
        faces = set()
        for dr, dc, label in [
            (1, 0, 'row+'), (-1, 0, 'row-'),
            (0, 1, 'col+'), (0, -1, 'col-'),
        ]:
            nr, nc = row + dr, col + dc
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]:
                if grid[nr, nc, layer] != 0:
                    faces.add(label)
        return faces

    def compute_placement_roll(
        self, mating_faces: set, grip_roll: float,
    ) -> float:
        """Choose placement roll that avoids obstructing mating faces.

        Gripper fingers span one axis of the block.  When grip_roll
        aligns with self.roll (mod pi), fingers run along the col
        axis and obstruct col+/col- faces.  Rotated 90 degrees they
        run along the row axis and obstruct row+/row- faces.

        The grip_roll is first snapped to the nearest grid-aligned
        angle (self.roll + n * pi/2) so placement always aligns
        with the structure grid.

        Arguments
        ---------
        mating_faces : set
            Horizontal directions with occupied neighbors.
        grip_roll : float
            Current gripper roll (radians).

        Returns
        -------
        float
            Chosen placement roll (radians).
        """
        delta_raw = grip_roll - self.roll
        n = round(delta_raw / (pi / 2))
        grip_roll = self.roll + n * (pi / 2)

        if not mating_faces:
            self.logger.info(f"not mating_faces roll = {grip_roll}")
            return grip_roll

        delta = (grip_roll - self.roll) % pi
        fingers_along_col = delta < pi / 4 or delta > 3 * pi / 4

        if fingers_along_col:
            obstructed = mating_faces & {'col+', 'col-'}
            alt_obstructed = mating_faces & {'row+', 'row-'}
        else:
            obstructed = mating_faces & {'row+', 'row-'}
            alt_obstructed = mating_faces & {'col+', 'col-'}

        if not obstructed:
            return grip_roll

        if not alt_obstructed:
            self.logger.debug(
                f"compute_placement_roll: rotating 90 deg to avoid "
                f"obstructing {obstructed}, "
                f"grip_roll: {grip_roll + pi / 2}"
            )
            return grip_roll + pi / 2

        if len(alt_obstructed) < len(obstructed):
            self.logger.warning(
                f"compute_placement_roll: both axes have mating "
                f"faces ({obstructed} vs {alt_obstructed}), "
                f"choosing fewer conflicts "
                f"returning {grip_roll + pi / 2}"
            )
            return grip_roll + pi / 2
        else:
            self.logger.warning(
                f"compute_placement_roll: both axes have mating "
                f"faces ({obstructed} vs {alt_obstructed}), "
                f"keeping current roll {grip_roll}"
            )
            return grip_roll

    # ── 3-Phase trajectory planning ───────────────────────────────────

    def plan_grasp(self, detected_objects: list[Object]):
        """Plan grasp trajectory: approach, descend, close, lift.

        Selects the first detected object whose type matches the
        next block in blocks_to_place, then generates a 4-state
        pick trajectory.

        Arguments
        ---------
        detected_objects : list[Object]
            Currently visible pile objects.

        Returns
        -------
        tuple
            (obj, states, context) on success, or
            (None, None, None) if no suitable block is found.
            *context* is a dict with keys 'pickup_roll',
            'target_cell', 'p_pick'.
        """
        if len(self.blocks_to_place) == 0:
            return None, None, None

        row, col, layer = self.blocks_to_place[0]
        next_block = self.get_block(row, col, layer)
        for detected_obj in detected_objects:
            if detected_obj.obj_type == next_block:
                obj = detected_obj
                break
        else:
            return None, None, None

        x, y = obj.center_xyz[0], obj.center_xyz[1]
        p_pick = np.array([x, y, self.PICK_Z])

        if not is_point_reachable(p_pick):
            self.logger.warning(
                f"Pick position {p_pick} is not reachable, "
                f"skipping block at "
                f"(row={row}, col={col}, layer={layer})"
            )
            return None, None, None

        pickup_roll = obj.angle if obj.angle is not None else 0.0
        pick_o = np.array([self.PICK_TILT, pickup_roll])
        # pick_o = np.array([self.PICK_TILT, obj.angle if ...])

        self.logger.debug(
            f"plan_grasp: {next_block} at ({x:.3f}, {y:.3f}) "
            f"with roll {pick_o[1]}, target cell "
            f"(row={row}, col={col}, layer={layer})"
        )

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
            # 3. Close gripper
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=pick_o,
                    gripper_open=False,
                ),
                min_duration=self.GRIPPER_DELAY,
                delay_before=self.GRIPPER_DELAY,
            ),
            # 4. Lift (roll aligned for grip check)
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=np.array([
                        self.PICK_TILT,
                        self._grip_check_roll(p_pick),
                    ]),
                    gripper_open=False,
                ),
                min_duration=self.PICK_DURATION,
            ),
        ]

        context = {
            'pickup_roll': obj.angle if obj.angle is not None else 0.0,
            'target_cell': (row, col, layer),
            'p_pick': p_pick,
        }

        return obj, states, context

    def plan_approach(
        self, target_cell, pickup_roll,
    ) -> list[TrajectoryState]:
        """Plan approach trajectory toward the structure.

        Moves from the lift position to an approach waypoint offset
        from the target cell.  The approach direction is computed to
        avoid occupied neighbors.

        Arguments
        ---------
        target_cell : tuple
            (row, col, layer) grid coordinates.
        pickup_roll : float
            Current gripper roll (radians).

        Returns
        -------
        list[TrajectoryState]
            Two waypoints: raised approach and final approach.
        """
        row, col, layer = target_cell
        p_place = self.get_world_position(row, col, layer - 1)
        approach_o = np.array([self.PICK_TILT, pickup_roll])
        approach_vec = self.compute_approach_vector(row, col, layer)

        p = p_place + approach_vec
        if not is_point_reachable(p):
            self.logger.info(
                f'p_place + approach_vec: {p}, '
                f'reachable: {is_point_reachable(p)} '
                f'-> will place from height'
            )
            p = p_place + np.array([0, 0, self.APPROACH_HEIGHT])

        return [
            # 1. Raised approach
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=approach_o,
                    gripper_open=False,
                ),
                min_duration=self.PLACE_DURATION,
            ),
            # 2. Final approach
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p,
                    o=approach_o,
                    gripper_open=False,
                ),
                min_duration=self.PLACE_DURATION,
            ),
        ]

    def plan_placement(
        self, row, col, layer, placement_roll,
    ) -> list[TrajectoryState]:
        """Plan placement trajectory: descend, release, retreat, ready.

        Retreat direction matches the approach vector (away from
        neighbors).

        Arguments
        ---------
        row : int
            Target grid row.
        col : int
            Target grid column.
        layer : int
            Target grid layer.
        placement_roll : float
            Gripper roll for placement (radians).

        Returns
        -------
        list[TrajectoryState]
            Four waypoints for the place phase.
        """
        p_place = self.get_world_position(row, col, layer - 1)
        place_o = np.array([self.PICK_TILT, placement_roll])
        approach_vec = self.compute_approach_vector(row, col, layer)
        p_retreat = p_place + approach_vec
        if not is_point_reachable(p_retreat):
            p_retreat = p_place + np.array([0, 0, self.APPROACH_HEIGHT])

        # Small upward nudge to help magnetic release
        offset_z = np.array([0, 0, 0.015])

        return [
            # 1. Descend to place
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_place.copy(),
                    o=place_o,
                    gripper_open=False,
                ),
                min_duration=self.PLACE_DURATION / 2,
            ),
            # 2. Release (small upward nudge to help magnetic release)
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_place.copy() + offset_z,
                    o=place_o,
                    gripper_open=True,
                ),
                min_duration=self.GRIPPER_DELAY,
                delay_before=self.GRIPPER_DELAY,
            ),
            # 3. Retreat along approach vector
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_retreat,
                    o=place_o,
                    gripper_open=True,
                ),
                min_duration=self.PLACE_DURATION / 2,
            ),
            # 4. Return to ready
            TrajectoryState(
                final_state=ManipulatorState(
                    q=Q_READY.copy(),
                    qd=np.zeros(len(JOINT_NAMES)),
                ),
                min_duration=self.PICK_DURATION,
            ),
        ]

    def plan_regrip(
        self, p_pick, new_roll,
    ) -> list[TrajectoryState]:
        """Plan recovery trajectory for a diagonal or bad grip.

        Robot is at approach height above the pickup with gripper
        closed.  Puts the block back, re-grips with *new_roll*,
        and lifts again.

        Arguments
        ---------
        p_pick : np.ndarray
            3D pickup position [x, y, z].
        new_roll : float
            Corrected gripper roll (radians).

        Returns
        -------
        list[TrajectoryState]
            Six waypoints: descend, open, retreat, descend, close, lift.
        """
        old_o = np.array([self.PICK_TILT, new_roll - pi / 4])
        new_o = np.array([self.PICK_TILT, new_roll])

        return [
            # 1. Descend to block (gripper still closed)
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=old_o,
                    gripper_open=False,
                ),
                min_duration=self.PICK_DURATION / 2,
            ),
            # 2. Open gripper
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=old_o,
                    gripper_open=True,
                ),
                min_duration=self.GRIPPER_DELAY,
                delay_before=self.GRIPPER_DELAY,
            ),
            # 3. Retreat upward
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=new_o,
                    gripper_open=True,
                ),
                min_duration=self.PICK_DURATION / 2,
            ),
            # 4. Descend with new roll
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=new_o,
                    gripper_open=True,
                ),
                min_duration=self.PICK_DURATION / 2,
            ),
            # 5. Close gripper
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=new_o,
                    gripper_open=False,
                ),
                min_duration=self.GRIPPER_DELAY,
                delay_before=self.GRIPPER_DELAY,
            ),
            # 6. Lift (roll aligned for grip check)
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=np.array([
                        self.PICK_TILT,
                        self._grip_check_roll(p_pick),
                    ]),
                    gripper_open=False,
                ),
                min_duration=self.PICK_DURATION / 2,
            ),
        ]

    # ── Visualization ─────────────────────────────────────────────────

    BLOCK_COLORS = {
        1: (1.0, 1.0, 0.0),   # YELLOW_BLOCK
        2: (0.0, 0.0, 1.0),   # BLUE_BLOCK
        3: (0.0, 1.0, 0.0),   # GREEN_BLOCK
        4: (1.0, 0.0, 0.0),   # RED_BLOCK
    }

    def visualize(self):
        """Open an interactive 3D popup showing the block grid."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')

        grid = self.block_grid
        filled = grid != 0

        colors = np.zeros(grid.shape + (4,))
        for val, rgb in self.BLOCK_COLORS.items():
            mask = grid == val
            colors[mask] = (*rgb, 0.9)

        ax.voxels(filled, facecolors=colors, edgecolors='gray', linewidth=0.5)

        ax.set_xlabel('Col')
        ax.set_ylabel('Row')
        ax.set_zlabel('Layer')
        ax.set_xlim(0, grid.shape[1])
        ax.set_ylim(0, grid.shape[0])
        ax.set_zlim(0, grid.shape[2])
        ax.set_xticks(range(grid.shape[1] + 1))
        ax.set_yticks(range(grid.shape[0] + 1))
        ax.set_zticks(range(grid.shape[2] + 1))
        ax.set_aspect('equal')
        ax.set_title(repr(self))

        plt.tight_layout()
        plt.show(block=True)

    # ── Dunder methods ────────────────────────────────────────────────

    def __repr__(self) -> str:
        """Return a compact summary: dimensions and block count."""
        l, w, h = self.block_grid.shape
        n = int(np.count_nonzero(self.block_grid))
        return f"BlockStructure({l}x{w}x{h}, {n} blocks)"

"""Post-placement verification and recovery.

Verifies block placement by moving the EE camera above the target,
scanning the worldmap, detecting blocks, re-estimating the structure
origin from detected neighbors, and checking the target block position.
If verification fails, performs an orbit scan to localize the misplaced
block and re-attempts the grasp-approach-place sequence.

Follows the callback-injection pattern (like RecoveryHandler): receives
injected functions for ROS operations — no ROS imports.
"""

from math import pi, cos, sin
from typing import Callable, Optional

import numpy as np

from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.kinematics.block_manipulator import ManipulatorState

from legobuilder.brain.block_structure import BlockStructure, is_point_reachable
from legobuilder.schemas import Object

from legobuilder.config import (
    Q_READY,
    JOINT_NAMES,
    BLOCK_SIZE,
    VERIFY_SCAN_HEIGHT,
    VERIFY_SCAN_DWELL_TIME,
    VERIFY_SCAN_INTERVAL,
    VERIFY_DETECT_TIMEOUT,
    VERIFY_POSITION_TOLERANCE,
    VERIFY_MOVE_DURATION,
    VERIFY_SCAN_TILT,
    VERIFY_SCAN_SOURCE,
    MAX_PLACEMENT_VERIFY_RETRIES,
    MAX_VERIFY_GRIP_RETRIES,
    ORBIT_SCAN_POSITIONS,
    ORBIT_SCAN_RADIUS,
    ORBIT_SCAN_HEIGHT,
    ORBIT_SCAN_DWELL_TIME,
)

from legobuilder_interfaces.msg import (
    IKRequestMsg,
    TrajectoryCommandMsg,
)


class PlacementVerifier:
    """Post-placement verification and recovery state machine.

    After the build pipeline completes a place phase, the verifier
    moves the EE camera above the target cell, scans, detects blocks,
    re-estimates the structure origin, and checks placement accuracy.
    On failure it performs an orbit scan, identifies the misplaced
    block, and re-attempts the full grasp-approach-place sequence.

    Attributes
    ----------
    structure : BlockStructure
        Reference to the target block structure.
    logger
        Logger instance for status messages.
    """

    # Verify states
    IDLE = 'idle'
    VERIFY_MOVE_TO_SCAN = 'verify_move_to_scan'
    VERIFY_DWELL_SCAN = 'verify_dwell_scan'
    VERIFY_DETECT = 'verify_detect'
    VERIFY_CHECK = 'verify_check'
    RECOVERY_ORBIT = 'recovery_orbit'
    RECOVERY_ORBIT_DWELL = 'recovery_orbit_dwell'
    RECOVERY_ORBIT_DETECT = 'recovery_orbit_detect'
    RECOVERY_IDENTIFY = 'recovery_identify'
    RECOVERY_GRASP = 'recovery_grasp'
    RECOVERY_GRIP_RETRY_LIFT = 'recovery_grip_retry_lift'
    RECOVERY_APPROACH = 'recovery_approach'
    RECOVERY_PLACE = 'recovery_place'

    PICK_TILT = -pi
    PICK_DURATION = 3.0
    PLACE_DURATION = 3.0
    GRIPPER_DELAY = 0.5
    APPROACH_HEIGHT = 0.1

    # ── Lifecycle ─────────────────────────────────────────────────────

    def __init__(
        self,
        send_ik_request_fn: Callable,
        publish_trajectory_fn: Callable,
        request_scan_fn: Callable,
        request_detect_fn: Callable,
        create_timer_fn: Callable,
        destroy_timer_fn: Callable,
        get_t_fn: Callable,
        structure: Optional[BlockStructure],
        logger,
    ):
        self._send_ik_request = send_ik_request_fn
        self._publish_trajectory = publish_trajectory_fn
        self._request_scan = request_scan_fn
        self._request_detect = request_detect_fn
        self._create_timer = create_timer_fn
        self._destroy_timer = destroy_timer_fn
        self._get_t = get_t_fn

        self.structure = structure
        self.logger = logger

        self._state: str = self.IDLE
        self._target_cell: Optional[tuple] = None
        self._pickup_context: Optional[dict] = None
        self._retry_count: int = 0
        self._grip_retry_count: int = 0

        # IK tracking
        self._ik_id: Optional[str] = None
        self._ik_data: Optional[dict] = None
        self._waiting_for_ik: bool = False

        # Timers
        self._scan_timer = None
        self._detect_timeout_timer = None
        self._dwell_end_timer = None

        # Orbit scan state
        self._orbit_waypoints: list = []
        self._orbit_index: int = 0
        self._accumulated_detections: list = []

        # Misplaced block for recovery
        self._misplaced_obj: Optional[Object] = None

        # Result callback set by pipeline
        self._on_result: Optional[Callable] = None

    # ── Entry point ───────────────────────────────────────────────────

    def start_verification(
        self,
        target_cell: tuple,
        pickup_context: dict,
        on_result: Callable,
    ) -> None:
        """Begin verification after a placement.

        Arguments
        ---------
        target_cell : tuple
            (row, col, layer) of the placed block.
        pickup_context : dict
            Pipeline pickup context (contains pickup_roll, etc.).
        on_result : callable
            Callback: on_result(result_str) where result is
            'verified' or 'failed'.
        """
        if self.is_active:
            self.logger.warning(
                'start_verification called while active — resetting first'
            )
            self.reset()

        self._target_cell = target_cell
        self._pickup_context = dict(pickup_context)
        self._on_result = on_result
        self._retry_count = 0
        self._grip_retry_count = 0
        self._accumulated_detections = []

        self.logger.info(
            f"Starting placement verification for "
            f"cell {target_cell}"
        )
        self._transition_to_move_to_scan()

    # ── State transitions ─────────────────────────────────────────────

    def _transition_to_move_to_scan(self) -> None:
        """Plan and send trajectory to position EE camera above target."""
        self._state = self.VERIFY_MOVE_TO_SCAN

        scan_states = self._plan_verify_scan_trajectory()
        if scan_states is None:
            self.logger.warning(
                "Cannot plan scan trajectory, failing verification"
            )
            self._finish('failed')
            return

        request_id = self._send_ik_request(
            scan_states, IKRequestMsg.REQUEST_PRIMARY,
        )
        self._ik_id = request_id
        self._waiting_for_ik = True
        self._ik_data = {
            'trajectory_states': scan_states,
            'phase': 'verify_scan',
        }

    def _transition_to_dwell_scan(self) -> None:
        """Arm is above target; start periodic scanning."""
        self._state = self.VERIFY_DWELL_SCAN
        self.logger.info(
            f"Verify dwell: scanning for "
            f"{VERIFY_SCAN_DWELL_TIME}s"
        )
        self._cancel_timer('_scan_timer')
        self._cancel_timer('_dwell_end_timer')
        self._scan_timer = self._create_timer(
            VERIFY_SCAN_INTERVAL, self._on_scan_tick,
        )
        self._dwell_end_timer = self._create_timer(
            VERIFY_SCAN_DWELL_TIME, self._on_dwell_complete,
        )

    def _transition_to_detect(self) -> None:
        """Request worldmap contour detection and start timeout."""
        self._state = self.VERIFY_DETECT
        self.logger.info("Verify detect: requesting worldmap detection")
        self._request_detect(source=VERIFY_SCAN_SOURCE)
        self._cancel_timer('_detect_timeout_timer')
        self._detect_timeout_timer = self._create_timer(
            VERIFY_DETECT_TIMEOUT, self._on_detect_timeout,
        )

    def _transition_to_orbit(self) -> None:
        """Generate orbit waypoints and start orbit scan sequence."""
        self._state = self.RECOVERY_ORBIT
        self._orbit_waypoints = self._generate_orbit_waypoints()
        self._orbit_index = 0
        self._accumulated_detections = []

        if not self._orbit_waypoints:
            self.logger.warning(
                "No reachable orbit waypoints, failing"
            )
            self._finish('failed')
            return

        self.logger.info(
            f"Starting orbit scan with "
            f"{len(self._orbit_waypoints)} waypoints"
        )
        self._move_to_orbit_waypoint()

    def _move_to_orbit_waypoint(self) -> None:
        """Move to the current orbit waypoint."""
        if self._orbit_index >= len(self._orbit_waypoints):
            self._state = self.RECOVERY_IDENTIFY
            self._accumulated_detections = self._deduplicate_detections(
                self._accumulated_detections,
            )
            self._do_recovery_identify()
            return

        self._state = self.RECOVERY_ORBIT

        pos, orient = self._orbit_waypoints[self._orbit_index]
        states = [
            TrajectoryState(
                final_state=ManipulatorState(
                    p=pos,
                    o=orient,
                    gripper_open=True,
                ),
                min_duration=VERIFY_MOVE_DURATION,
            ),
        ]

        request_id = self._send_ik_request(
            states, IKRequestMsg.REQUEST_PRIMARY,
        )
        self._ik_id = request_id
        self._waiting_for_ik = True
        self._ik_data = {
            'trajectory_states': states,
            'phase': 'orbit_move',
        }

    def _transition_to_orbit_dwell(self) -> None:
        """Dwell and scan at the current orbit position."""
        self._state = self.RECOVERY_ORBIT_DWELL
        self._cancel_timer('_scan_timer')
        self._cancel_timer('_dwell_end_timer')
        self._scan_timer = self._create_timer(
            VERIFY_SCAN_INTERVAL, self._on_scan_tick,
        )
        self._dwell_end_timer = self._create_timer(
            ORBIT_SCAN_DWELL_TIME, self._on_orbit_dwell_complete,
        )

    def _transition_to_orbit_detect(self) -> None:
        """Request detection at current orbit position."""
        self._state = self.RECOVERY_ORBIT_DETECT
        self._request_detect(source=VERIFY_SCAN_SOURCE)
        self._cancel_timer('_detect_timeout_timer')
        self._detect_timeout_timer = self._create_timer(
            VERIFY_DETECT_TIMEOUT, self._on_orbit_detect_timeout,
        )

    # ── Callback dispatchers ──────────────────────────────────────────

    def on_trajectory_complete(self) -> None:
        """Dispatch trajectory completion by current verify state."""
        if self._waiting_for_ik:
            self.logger.warning(
                'Ignoring trajectory_complete while waiting for IK'
            )
            return
        if self._state == self.VERIFY_MOVE_TO_SCAN:
            self._transition_to_dwell_scan()
        elif self._state == self.RECOVERY_ORBIT:
            self._transition_to_orbit_dwell()
        elif self._state == self.RECOVERY_GRASP:
            self._on_recovery_grasp_complete()
        elif self._state == self.RECOVERY_GRIP_RETRY_LIFT:
            self._on_grip_retry_lift_complete()
        elif self._state == self.RECOVERY_APPROACH:
            self._on_recovery_approach_complete()
        elif self._state == self.RECOVERY_PLACE:
            self._on_recovery_place_complete()

    def on_grip_failure(self) -> None:
        """Handle grip failure during recovery grasp.

        If within the retry limit, plans a lift trajectory (open gripper,
        move to safe height above misplaced block), then retries the
        recovery grasp.  If retries exhausted, finishes with 'failed'.
        """
        if self._state != self.RECOVERY_GRASP:
            self.logger.warning(
                f"on_grip_failure called in unexpected state "
                f"{self._state}, ignoring"
            )
            return

        self._grip_retry_count += 1
        if self._grip_retry_count > MAX_VERIFY_GRIP_RETRIES:
            self.logger.warning(
                f"Recovery grip retry limit reached "
                f"({MAX_VERIFY_GRIP_RETRIES}), failing verification"
            )
            self._finish('failed')
            return

        self.logger.info(
            f"Grip failure during recovery, "
            f"retry {self._grip_retry_count}/{MAX_VERIFY_GRIP_RETRIES}"
        )
        self._plan_grip_retry_lift()

    def _plan_grip_retry_lift(self) -> None:
        """Plan a lift trajectory with open gripper above the misplaced block."""
        obj = self._misplaced_obj
        if obj is None:
            self.logger.error("No misplaced object for grip retry lift")
            self._finish('failed')
            return

        x, y, _ = obj.center_xyz
        p_above = np.array([
            x, y, self.structure.PICK_Z + self.APPROACH_HEIGHT,
        ])

        if not is_point_reachable(p_above):
            self.logger.warning(
                f"Grip retry lift position {p_above} not reachable"
            )
            self._finish('failed')
            return

        pick_roll = -obj.angle if obj.angle is not None else 0.0
        lift_o = np.array([self.PICK_TILT, pick_roll])

        states = [
            TrajectoryState(
                final_state=ManipulatorState(
                    p=np.array([x, y, self.structure.PICK_Z]),
                    o=lift_o,
                    gripper_open=True,
                ),
                min_duration=self.GRIPPER_DELAY,
            ),
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_above,
                    o=lift_o,
                    gripper_open=True,
                ),
                min_duration=self.PICK_DURATION / 2,
            ),
        ]

        self._state = self.RECOVERY_GRIP_RETRY_LIFT

        request_id = self._send_ik_request(
            states, IKRequestMsg.REQUEST_PRIMARY,
        )
        self._ik_id = request_id
        self._waiting_for_ik = True
        self._ik_data = {
            'trajectory_states': states,
            'phase': 'recovery_grip_retry_lift',
        }

    def _on_grip_retry_lift_complete(self) -> None:
        """Lift done after grip failure, retry recovery grasp."""
        self.logger.info(
            "Grip retry lift complete, re-attempting recovery grasp"
        )
        self._plan_recovery_grasp()

    def on_ik_response(
        self,
        request_id: str,
        success: bool,
        q_solutions: list[float],
    ) -> None:
        """Handle IK response during verification/recovery phases."""
        if request_id != self._ik_id:
            return
        self._ik_id = None
        self._waiting_for_ik = False

        if not success:
            self.logger.error(
                f"Verification IK failed in state {self._state}"
            )
            self._finish('failed')
            return

        data = self._ik_data
        self._ik_data = None

        from legobuilder.brain.ros_bridge import apply_ik_solutions
        trajectory_states = data['trajectory_states']
        apply_ik_solutions(trajectory_states, q_solutions)

        phase = data.get('phase')

        if phase == 'verify_scan':
            self._publish_trajectory(
                trajectory_states,
                TrajectoryCommandMsg.COMMAND_REPLACE,
            )
        elif phase == 'orbit_move':
            self._publish_trajectory(
                trajectory_states,
                TrajectoryCommandMsg.COMMAND_REPLACE,
            )
        elif phase == 'recovery_grasp':
            self._state = self.RECOVERY_GRASP
            self._publish_trajectory(
                trajectory_states,
                TrajectoryCommandMsg.COMMAND_REPLACE,
            )
        elif phase == 'recovery_grip_retry_lift':
            self._state = self.RECOVERY_GRIP_RETRY_LIFT
            self._publish_trajectory(
                trajectory_states,
                TrajectoryCommandMsg.COMMAND_REPLACE,
            )
        elif phase == 'recovery_approach':
            self._state = self.RECOVERY_APPROACH
            self._publish_trajectory(
                trajectory_states,
                TrajectoryCommandMsg.COMMAND_REPLACE,
            )
        elif phase == 'recovery_place':
            self._state = self.RECOVERY_PLACE
            self._publish_trajectory(
                trajectory_states,
                TrajectoryCommandMsg.COMMAND_REPLACE,
            )

    def on_worldmap_detections(
        self, detected_objects: list[Object],
    ) -> None:
        """Receive worldmap contour detection results."""
        if self._state == self.VERIFY_DETECT:
            self._cancel_timer('_detect_timeout_timer')
            result = self._check_placement(detected_objects)
            self.logger.info(
                f"Verification check: {result} "
                f"({len(detected_objects)} objects detected)"
            )
            if result == 'verified':
                self._finish('verified')
            elif result == 'retry':
                self._retry_count += 1
                if self._retry_count > MAX_PLACEMENT_VERIFY_RETRIES:
                    self._finish('failed')
                else:
                    self._transition_to_orbit()
            else:
                self._finish('failed')

        elif self._state == self.RECOVERY_ORBIT_DETECT:
            self._cancel_timer('_detect_timeout_timer')
            self._accumulated_detections.extend(detected_objects)
            self._orbit_index += 1
            self._move_to_orbit_waypoint()

    # ── Timer callbacks ───────────────────────────────────────────────

    def _on_scan_tick(self) -> None:
        """Periodic scan during dwell."""
        self._request_scan()

    def _on_dwell_complete(self) -> None:
        """Dwell period finished; stop scanning, request detection."""
        self._cancel_timer('_dwell_end_timer')
        self._cancel_timer('_scan_timer')
        self._transition_to_detect()

    def _on_detect_timeout(self) -> None:
        """Detection timed out during verify phase."""
        self._cancel_timer('_detect_timeout_timer')
        self.logger.warning("Verify detect timed out")
        # Treat as empty detection — retry with orbit
        self._retry_count += 1
        if self._retry_count > MAX_PLACEMENT_VERIFY_RETRIES:
            self._finish('failed')
        else:
            self._transition_to_orbit()

    def _on_orbit_dwell_complete(self) -> None:
        """Orbit dwell finished; request detection."""
        self._cancel_timer('_dwell_end_timer')
        self._cancel_timer('_scan_timer')
        self._transition_to_orbit_detect()

    def _on_orbit_detect_timeout(self) -> None:
        """Detection timed out during orbit scan."""
        self._cancel_timer('_detect_timeout_timer')
        self.logger.warning(
            f"Orbit detect timed out at waypoint "
            f"{self._orbit_index}"
        )
        # Move to next waypoint without detections
        self._orbit_index += 1
        self._move_to_orbit_waypoint()

    # ── Verification logic ────────────────────────────────────────────

    def _check_placement(
        self, detected_objects: list[Object],
    ) -> str:
        """Check if the target block is correctly placed.

        Uses face connections as the primary verification signal:
        a block integrated into a cohesive structure will be detected
        as connected to its placed neighbors via face_conns_xyzs.
        Falls back to distance-only for the first block on a layer
        (no neighbors to connect to).

        Returns
        -------
        str
            'verified', 'retry', or 'failed'.
        """
        if not detected_objects:
            self.logger.info("Verify: no objects detected")
            return 'retry'

        row, col, layer = self._target_cell
        expected_type_val = self.structure.block_grid[row, col, layer]
        if expected_type_val == 0:
            self.logger.warning("Verify: target cell is empty in block_grid")
            return 'failed'

        from legobuilder.schemas import ObjectType
        expected_type = ObjectType(expected_type_val)

        # Re-estimate origin from detected neighbors
        self.structure.estimate_origin_from_detections(
            detected_objects, self._target_cell,
        )

        # Expected world position (with possibly updated origin)
        expected_pos = self.structure.get_world_position(row, col, layer)

        # Count placed same-layer neighbors (placed_grid, not block_grid —
        # only physically placed blocks appear in detection)
        placed_neighbor_count = 0
        placed = self.structure.placed_grid
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nr, nc = row + dr, col + dc
            if (0 <= nr < placed.shape[0]
                    and 0 <= nc < placed.shape[1]
                    and placed[nr, nc, layer] != 0):
                placed_neighbor_count += 1

        self.logger.info(
            f"Verify: ({row},{col},{layer}) type={expected_type.name}, "
            f"placed_neighbors={placed_neighbor_count}"
        )

        # Score all type-matching candidates: distance + connection info.
        candidates = []
        for obj in detected_objects:
            if obj.obj_type != expected_type:
                continue
            dx = obj.center_xyz[0] - expected_pos[0]
            dy = obj.center_xyz[1] - expected_pos[1]
            dist = np.sqrt(dx**2 + dy**2)
            n_conns = len(obj.face_conns_xyzs)
            candidates.append((obj, dist, n_conns > 0, n_conns))

        if not candidates:
            self.logger.info(f"Verify: no {expected_type.name} detected")
            return 'retry'

        # Sort: connected first, then closest
        candidates.sort(key=lambda c: (not c[2], c[1]))
        best_obj, best_dist, best_connected, best_n_conns = candidates[0]

        self.logger.info(
            f"Verify: best candidate dist={best_dist:.4f}m, "
            f"connected={best_connected} ({best_n_conns} faces)"
        )

        if placed_neighbor_count > 0:
            # Block should be part of cohesive structure
            if best_connected and best_dist < BLOCK_SIZE:
                self.logger.info(
                    f"Verify PASS (connected): "
                    f"{best_n_conns} face connection(s), "
                    f"dist={best_dist:.4f}m"
                )
                return 'verified'

            if best_connected and best_dist < 2 * BLOCK_SIZE:
                self.logger.warning(
                    f"Verify PASS (connected, moderate dist): "
                    f"dist={best_dist:.4f}m — possible origin drift"
                )
                return 'verified'

            if not best_connected and best_dist < VERIFY_POSITION_TOLERANCE:
                # Close but detection may have split the contour
                self.logger.warning(
                    f"Verify PASS (close, not connected): "
                    f"dist={best_dist:.4f}m, expected "
                    f"{placed_neighbor_count} neighbor(s) but "
                    f"no connections detected"
                )
                return 'verified'

            self.logger.info(
                f"Verify FAIL: connected={best_connected}, "
                f"dist={best_dist:.4f}m"
            )
            return 'retry'

        else:
            # First block on layer — distance check only
            if best_dist < VERIFY_POSITION_TOLERANCE:
                self.logger.info(
                    f"Verify PASS (first block): "
                    f"dist={best_dist:.4f}m"
                )
                return 'verified'

            self.logger.info(
                f"Verify FAIL (first block): "
                f"dist={best_dist:.4f}m > "
                f"{VERIFY_POSITION_TOLERANCE:.4f}m"
            )
            return 'retry'

    def _identify_misplaced_block(
        self, detected_objects: list[Object],
    ) -> Optional[Object]:
        """Find the misplaced block among detected objects.

        1. Compute expected position of target cell
        2. Filter by type, distance, and z
        3. Exclude correctly-placed neighbor positions
        4. Return closest remaining candidate

        Returns
        -------
        Object or None
            The detected misplaced block, or None.
        """
        if not detected_objects:
            return None

        row, col, layer = self._target_cell
        expected_type_val = self.structure.block_grid[row, col, layer]
        if expected_type_val == 0:
            return None

        from legobuilder.schemas import ObjectType
        expected_type = ObjectType(expected_type_val)
        expected_pos = self.structure.get_world_position(
            row, col, layer,
        )
        expected_z = expected_pos[2]

        # Filter candidates: matching type, within 3*BLOCK_SIZE, z match
        candidates = []
        for obj in detected_objects:
            if obj.obj_type != expected_type:
                continue
            dz = abs(obj.center_xyz[2] - expected_z)
            if dz > BLOCK_SIZE:
                continue
            dx = obj.center_xyz[0] - expected_pos[0]
            dy = obj.center_xyz[1] - expected_pos[1]
            dist = np.sqrt(dx**2 + dy**2)
            if dist > BLOCK_SIZE * 3:
                continue
            candidates.append((obj, dist))

        if not candidates:
            return None

        # Exclude detections matching correctly-placed neighbors
        neighbors = self.structure.get_same_layer_neighbors(
            row, col, layer,
        )
        placed_positions = []
        for (nr, nc, nl) in neighbors:
            if (nr, nc, nl) == (row, col, layer):
                continue
            if self.structure.placed_grid[nr, nc, nl] != 0:
                placed_positions.append(
                    self.structure.get_world_position(nr, nc, nl)
                )

        remaining = []
        for (obj, dist) in candidates:
            is_neighbor = False
            for pp in placed_positions:
                d = np.sqrt(
                    (obj.center_xyz[0] - pp[0])**2
                    + (obj.center_xyz[1] - pp[1])**2
                )
                if d < VERIFY_POSITION_TOLERANCE:
                    is_neighbor = True
                    break
            if not is_neighbor:
                remaining.append((obj, dist))

        if not remaining:
            return None

        remaining.sort(key=lambda x: x[1])
        return remaining[0][0]

    def _do_recovery_identify(self) -> None:
        """Identify the misplaced block from accumulated detections."""
        self._misplaced_obj = self._identify_misplaced_block(
            self._accumulated_detections,
        )

        if self._misplaced_obj is None:
            self.logger.warning(
                "Could not identify misplaced block from "
                f"{len(self._accumulated_detections)} detections"
            )
            self._finish('failed')
            return

        self.logger.info(
            f"Identified misplaced block at "
            f"({self._misplaced_obj.center_xyz[0]:.3f}, "
            f"{self._misplaced_obj.center_xyz[1]:.3f}, "
            f"{self._misplaced_obj.center_xyz[2]:.3f})"
        )
        self._plan_recovery_grasp()

    # ── Recovery grasp/approach/place ─────────────────────────────────

    def _plan_recovery_grasp(self) -> None:
        """Plan a straight-down grasp of the misplaced block."""
        obj = self._misplaced_obj
        x, y, z = obj.center_xyz
        p_pick = np.array([x, y, self.structure.PICK_Z])

        if not is_point_reachable(p_pick):
            self.logger.warning(
                f"Recovery pick position {p_pick} not reachable"
            )
            self._finish('failed')
            return

        pick_roll = -obj.angle if obj.angle is not None else 0.0
        pick_o = np.array([self.PICK_TILT, pick_roll])

        states = [
            # Approach above misplaced block
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=pick_o,
                    gripper_open=True,
                ),
                min_duration=self.PICK_DURATION,
            ),
            # Descend
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=pick_o,
                    gripper_open=True,
                ),
                min_duration=self.PICK_DURATION / 2,
            ),
            # Close gripper
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick.copy(),
                    o=pick_o,
                    gripper_open=False,
                ),
                min_duration=self.GRIPPER_DELAY,
                delay_before=self.GRIPPER_DELAY,
            ),
            # Lift
            TrajectoryState(
                final_state=ManipulatorState(
                    p=p_pick + np.array([0, 0, self.APPROACH_HEIGHT]),
                    o=pick_o,
                    gripper_open=False,
                ),
                min_duration=self.PICK_DURATION,
            ),
        ]

        # Store recovery context
        self._pickup_context['p_pick'] = p_pick
        self._pickup_context['pickup_roll'] = pick_roll

        request_id = self._send_ik_request(
            states, IKRequestMsg.REQUEST_PRIMARY,
        )
        self._ik_id = request_id
        self._waiting_for_ik = True
        self._ik_data = {
            'trajectory_states': states,
            'phase': 'recovery_grasp',
        }

    def _on_recovery_grasp_complete(self) -> None:
        """Grasp done, plan approach to structure."""
        row, col, layer = self._target_cell
        pickup_roll = self._pickup_context.get('pickup_roll', 0.0)

        mating_faces = self.structure.get_horizontal_mating_faces(
            row, col, layer,
        )
        placement_roll = self.structure.compute_placement_roll(
            mating_faces, pickup_roll,
        )
        self._pickup_context['placement_roll'] = placement_roll

        approach_states = self.structure.plan_approach(
            self._target_cell, placement_roll,
        )

        request_id = self._send_ik_request(
            approach_states, IKRequestMsg.REQUEST_PRIMARY,
        )
        self._ik_id = request_id
        self._waiting_for_ik = True
        self._ik_data = {
            'trajectory_states': approach_states,
            'phase': 'recovery_approach',
        }

    def _on_recovery_approach_complete(self) -> None:
        """Approach done, plan placement."""
        row, col, layer = self._target_cell
        placement_roll = self._pickup_context.get(
            'placement_roll', 0.0,
        )

        place_states = self.structure.plan_placement(
            row, col, layer, placement_roll,
            return_to_ready=False,
        )

        request_id = self._send_ik_request(
            place_states, IKRequestMsg.REQUEST_PRIMARY,
        )
        self._ik_id = request_id
        self._waiting_for_ik = True
        self._ik_data = {
            'trajectory_states': place_states,
            'phase': 'recovery_place',
        }

    def _on_recovery_place_complete(self) -> None:
        """Recovery placement done, re-verify."""
        self.logger.info(
            "Recovery placement complete, re-verifying"
        )
        self._transition_to_move_to_scan()

    # ── Trajectory planning ───────────────────────────────────────────

    def _plan_verify_scan_trajectory(
        self,
    ) -> Optional[list[TrajectoryState]]:
        """Plan trajectory to position EE camera above target cell.

        Returns
        -------
        list[TrajectoryState] or None
            Single-state trajectory, or None if unreachable.
        """
        row, col, layer = self._target_cell
        target_pos = self.structure.get_world_position(
            row, col, layer,
        )
        scan_pos = np.array([
            target_pos[0],
            target_pos[1],
            target_pos[2] + VERIFY_SCAN_HEIGHT,
        ])

        if not is_point_reachable(scan_pos):
            return None

        scan_roll = BlockStructure._grip_check_roll(scan_pos)

        return [
            TrajectoryState(
                final_state=ManipulatorState(
                    p=scan_pos,
                    o=np.array([VERIFY_SCAN_TILT, scan_roll]),
                    gripper_open=True,
                ),
                min_duration=VERIFY_MOVE_DURATION,
            ),
        ]

    def _generate_orbit_waypoints(
        self,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Generate orbit scan waypoints around the target cell.

        Returns
        -------
        list of (position, orientation)
            Reachable waypoints at ORBIT_SCAN_HEIGHT above target,
            offset laterally by ORBIT_SCAN_RADIUS.
        """
        row, col, layer = self._target_cell
        target_pos = self.structure.get_world_position(
            row, col, layer,
        )

        waypoints = []
        for i in range(ORBIT_SCAN_POSITIONS):
            angle = 2 * pi * i / ORBIT_SCAN_POSITIONS
            offset_x = ORBIT_SCAN_RADIUS * cos(angle)
            offset_y = ORBIT_SCAN_RADIUS * sin(angle)
            pos = np.array([
                target_pos[0] + offset_x,
                target_pos[1] + offset_y,
                target_pos[2] + ORBIT_SCAN_HEIGHT,
            ])

            if not is_point_reachable(pos):
                continue

            scan_roll = BlockStructure._grip_check_roll(pos)
            orient = np.array([VERIFY_SCAN_TILT, scan_roll])
            waypoints.append((pos, orient))

        return waypoints

    # ── Helpers ────────────────────────────────────────────────────────

    def _deduplicate_detections(self, detections, merge_radius=None):
        """Merge detections within merge_radius into single representatives."""
        if merge_radius is None:
            merge_radius = BLOCK_SIZE * 0.5
        merged = []
        used = set()
        for i, d in enumerate(detections):
            if i in used:
                continue
            cluster = [d]
            for j in range(i + 1, len(detections)):
                if j in used:
                    continue
                other = detections[j]
                dist = np.linalg.norm(
                    np.array(d.center_xyz)[:2] - np.array(other.center_xyz)[:2]
                )
                if dist < merge_radius:
                    cluster.append(other)
                    used.add(j)
            avg_xyz = np.mean(
                [np.array(c.center_xyz) for c in cluster], axis=0,
            )
            representative = cluster[0]
            representative.center_xyz = (avg_xyz[0], avg_xyz[1], avg_xyz[2])
            merged.append(representative)
        return merged

    def _cancel_timer(self, attr_name: str) -> None:
        """Cancel and destroy a timer by attribute name."""
        timer = getattr(self, attr_name, None)
        if timer is not None:
            timer.cancel()
            self._destroy_timer(timer)
            setattr(self, attr_name, None)

    def _finish(self, result: str) -> None:
        """Clean up and report result to pipeline."""
        self._cancel_timer('_scan_timer')
        self._cancel_timer('_detect_timeout_timer')
        self._cancel_timer('_dwell_end_timer')
        self._state = self.IDLE
        self._ik_id = None
        self._ik_data = None
        self._waiting_for_ik = False
        self._misplaced_obj = None
        self._orbit_waypoints = []
        self._accumulated_detections = []

        self.logger.info(
            f"Verification result: {result} for "
            f"cell {self._target_cell}"
        )

        if self._on_result is not None:
            self._on_result(result)

    def reset(self) -> None:
        """Reset all verifier state (called on pipeline clear)."""
        self._cancel_timer('_scan_timer')
        self._cancel_timer('_detect_timeout_timer')
        self._cancel_timer('_dwell_end_timer')
        self._state = self.IDLE
        self._target_cell = None
        self._pickup_context = None
        self._retry_count = 0
        self._grip_retry_count = 0
        self._ik_id = None
        self._ik_data = None
        self._waiting_for_ik = False
        self._misplaced_obj = None
        self._orbit_waypoints = []
        self._orbit_index = 0
        self._accumulated_detections = []
        self._on_result = None

    @property
    def is_active(self) -> bool:
        """True if verification is in progress."""
        return self._state != self.IDLE

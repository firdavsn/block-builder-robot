"""3-phase build state machine extracted from BrainNode.

Coordinates the grasp -> approach -> place pipeline using injected
callback functions for ROS operations (publishing, timers, FK), keeping
the pipeline fully decoupled from the ROS node layer.
"""

from collections import defaultdict
from math import pi
from typing import Callable, Optional

import numpy as np

from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.kinematics.block_manipulator import ManipulatorState

from legobuilder.brain.block_structure import BlockStructure
from legobuilder.brain.ros_bridge import apply_ik_solutions
from legobuilder.schemas import ObjectType, Object

from legobuilder.config import (
    Q_READY,
    JOINT_NAMES,
    DURATION,
    COLLISION_WAIT_DURATION,
    PILE_X_MIN,
    QUEUE_MOVEMENT_THRESHOLD,
    ARM_OCCLUSION_RADII,
    BASE_MOTOR_POS,
    GRIP_FAILURE_RECOVERY,
    DIAGONAL_GRIP_MAX_RETRIES,
    VISUAL_GRIP_CHECK,
)

from legobuilder_interfaces.msg import (
    IKRequestMsg,
    TrajectoryCommandMsg,
)


class BuildPipeline:
    """3-phase build state machine: grasp -> approach -> place.

    Receives callback functions for all ROS operations so it remains
    decoupled from the ROS node.  The pipeline tracks its current
    build phase, pending objects, IK requests, and occlusion state.

    Attributes
    ----------
    structure : BlockStructure or None
        The target block structure being assembled.
    logger
        ROS logger instance.
    executing_trajectory : bool
        True while the manipulator is executing a trajectory.
    pending_objects : list[Object]
        Queue of pile objects waiting to be processed.
    occlusion_footprint : list[tuple[float, float, float]]
        Precomputed (x, y, radius) circles for arm occlusion checks.
    pending_placement : ObjectType or None
        The block type currently being placed (set during place phase).
    """

    # ── Lifecycle ─────────────────────────────────────────────────────

    def __init__(
        self,
        # --- Callback functions for ROS operations ---
        send_ik_request_fn: Callable[[list, int], str],
        publish_trajectory_fn: Callable[[list, int], None],
        request_grip_check_fn: Callable[[], str],
        create_timer_fn: Callable[[float, Callable], object],
        destroy_timer_fn: Callable[[object], None],
        get_t_fn: Callable[[], float],
        fkin_all_fn: Callable[[np.ndarray], dict],
        # --- Domain objects ---
        structure: Optional[BlockStructure],
        logger,
    ):
        """Initialize the build pipeline with injected callbacks.

        Arguments
        ---------
        send_ik_request_fn : callable
            (states, request_type) -> request_id.
        publish_trajectory_fn : callable
            (states, command) -> None.
        request_grip_check_fn : callable
            () -> request_id or None.
        create_timer_fn : callable
            (period, callback) -> timer.
        destroy_timer_fn : callable
            (timer) -> None.
        get_t_fn : callable
            () -> float returning seconds since node start.
        fkin_all_fn : callable
            (q) -> dict returning joint positions by name.
        structure : BlockStructure or None
            Target structure (None disables build pipeline).
        logger
            ROS logger instance.
        """
        self._send_ik_request = send_ik_request_fn
        self._publish_trajectory = publish_trajectory_fn
        self._request_grip_check = request_grip_check_fn
        self._create_timer = create_timer_fn
        self._destroy_timer = destroy_timer_fn
        self._get_t = get_t_fn
        self._fkin_all = fkin_all_fn

        self.structure = structure
        self.logger = logger

        self.executing_trajectory: bool = False
        self.pending_objects: list[Object] = []
        self.occlusion_footprint: list[tuple[float, float, float]] = []
        self._validation_grace_until: float = 0.0

        self._build_phase: str | None = None
        self._pickup_context: dict | None = None
        self._diagonal_retries: int = 0
        self.pending_placement: ObjectType | None = None

        self._last_q: np.ndarray | None = None

        self._primary_ik_id: str | None = None
        self._primary_ik_data: dict | None = None

        self._grip_check_counter: int = 0
        self._pending_grip_check_id: str | None = None
        self._grip_check_timer = None

    # ── Detection entry point ─────────────────────────────────────────

    def on_new_detections(
        self,
        detected_objects: list[Object],
        is_manipulator_online: bool,
    ) -> None:
        """Entry point after the perception pipeline runs.

        Receives all detected objects (before pile filtering) and
        handles: manipulator online check, empty check, structure
        None check, pile filtering, queue management, and dispatch.

        Arguments
        ---------
        detected_objects : list[Object]
            All objects from the current detection cycle.
        is_manipulator_online : bool
            True if both manipulator and IK solver are online.
        """
        if not is_manipulator_online:
            return

        if not detected_objects:
            if (self.executing_trajectory
                    and self._get_t() >= self._validation_grace_until):
                self.validate_queue([])
            return

        if self.structure is None:
            return

        detected_pile = [
            obj for obj in detected_objects
            if obj.center_xyz[0] > PILE_X_MIN and obj.obj_type.is_block()
        ]

        if self.executing_trajectory or self._primary_ik_id is not None:
            if self._get_t() >= self._validation_grace_until:
                self.validate_queue(detected_pile)
        else:
            if not detected_pile:
                return

            self.logger.info(
                f"Detected {len(detected_pile)} pile blocks"
            )
            type_counts = defaultdict(int)
            for obj in detected_pile:
                type_counts[obj.obj_type] += 1
            for obj_type, count in type_counts.items():
                self.logger.info(f"  {obj_type.name}: {count}")

            self.pending_objects = detected_pile.copy()
            self.process_next_object()

    # ── Object processing ─────────────────────────────────────────────

    def process_next_object(self) -> None:
        """Process the next pending object via the 3-phase build flow.

        Plans grasp phase and sends an async IK request, then
        returns immediately.
        """
        if not self.pending_objects:
            self.executing_trajectory = False
            self.occlusion_footprint = []
            return

        result = self.structure.plan_grasp(
            detected_objects=self.pending_objects,
        )
        obj, grasp_states, context = result
        if obj is None or grasp_states is None:
            self.executing_trajectory = False
            self.occlusion_footprint = []
            return

        if obj in self.pending_objects:
            self.pending_objects.remove(obj)

        self.logger.info(
            f"Processing {obj.obj_type.name}"
            f" at ({obj.center_xyz[0]:.3f}, {obj.center_xyz[1]:.3f})"
        )

        context['obj'] = obj
        self._pickup_context = context
        self._diagonal_retries = 0

        request_id = self._send_ik_request(
            grasp_states, IKRequestMsg.REQUEST_PRIMARY
        )
        self._primary_ik_id = request_id
        self._primary_ik_data = {
            'obj': obj,
            'trajectory_states': grasp_states,
            'phase': 'grasp',
        }
        self.logger.info(
            f"Sent grasp IK request {request_id} "
            f"for {obj.obj_type.name}"
        )

    # ── Trajectory completion dispatch ────────────────────────────────

    def on_trajectory_complete(self, states_executed: int) -> None:
        """Dispatch trajectory completion to the current phase handler.

        Arguments
        ---------
        states_executed : int
            Number of trajectory states the manipulator executed.
        """
        self.logger.debug(
            f"Trajectory completed. States executed: {states_executed}"
            f" build_phase={self._build_phase}"
        )

        if self._build_phase == 'grasp':
            self.on_grasp_complete()
        elif self._build_phase == 'approach':
            self.on_approach_complete()
        elif self._build_phase == 'place':
            self.on_place_complete()
        else:
            self.process_next_object()

    # ── Phase 1: Grasp ────────────────────────────────────────────────

    def on_grasp_complete(self) -> None:
        """Handle grasp phase completion.

        If visual grip checking is enabled, sends a grip check
        request and waits for a response (or timeout).  Otherwise,
        proceeds directly to the approach phase.
        """
        if VISUAL_GRIP_CHECK:
            request_id = self._request_grip_check()
            if request_id is not None:
                self._pending_grip_check_id = request_id
                self.logger.info(
                    f"Sent visual grip check request {request_id}"
                )

                from legobuilder.config import GRIP_CHECK_TIMEOUT
                self._grip_check_timer = self._create_timer(
                    GRIP_CHECK_TIMEOUT, self.on_grip_check_timeout
                )
                return

        self.proceed_to_approach()

    def on_grip_check_response(
        self,
        quality: int,
        diagonal_score: float,
        height_score: float,
        GRIP_NO_FRAME: int,
        GRIP_DIAGONAL: int,
        GRIP_PARTIAL: int,
        GRIP_LOW: int,
        GRIP_HIGH: int,
        request_id: str,
    ) -> None:
        """Handle grip quality response from the detector.

        The GripCheckResponseMsg constants are passed as parameters
        to avoid importing ROS message types into pipeline logic.

        Arguments
        ---------
        quality : int
            Grip quality classification constant.
        diagonal_score : float
            Diagonal alignment score from visual check.
        height_score : float
            Height alignment score from visual check.
        GRIP_NO_FRAME : int
            Constant: no end-effector frame available.
        GRIP_DIAGONAL : int
            Constant: diagonal grip detected.
        GRIP_PARTIAL : int
            Constant: partial grip detected.
        GRIP_LOW : int
            Constant: grip too low on block.
        GRIP_HIGH : int
            Constant: grip too high on block.
        request_id : str
            ID of the grip check request this responds to.
        """
        if request_id != self._pending_grip_check_id:
            return
        self._pending_grip_check_id = None

        if self._grip_check_timer is not None:
            self._grip_check_timer.cancel()
            self._destroy_timer(self._grip_check_timer)
            self._grip_check_timer = None

        self.logger.info(
            f"Grip check response: quality={quality} "
            f"diag={diagonal_score:.2f} height={height_score:.2f}"
        )

        if quality == GRIP_NO_FRAME:
            self.logger.warn(
                "No EE frame for visual grip check, "
                "proceeding anyway"
            )
            self.proceed_to_approach()
            return

        if quality == GRIP_LOW:
            self.handle_low_grip(
                f"visual check (quality={quality})"
            )
            return

        is_bad = quality in (GRIP_DIAGONAL, GRIP_PARTIAL, GRIP_HIGH)
        if is_bad:
            self.handle_bad_grip(
                f"visual check (quality={quality})"
            )
            return

        self.proceed_to_approach()

    def on_grip_check_timeout(self) -> None:
        """Timer callback: visual grip check timed out."""
        if self._pending_grip_check_id is not None:
            self.logger.warn(
                f"Grip check {self._pending_grip_check_id} "
                f"timed out, proceeding anyway"
            )
            self._pending_grip_check_id = None
        if self._grip_check_timer is not None:
            self._grip_check_timer.cancel()
            self._destroy_timer(self._grip_check_timer)
            self._grip_check_timer = None
        self.proceed_to_approach()

    def handle_bad_grip(self, reason: str) -> None:
        """Handle bad grip: attempt re-grip or abort to Q_READY.

        Rotates the grip by 45 degrees and re-attempts.  After
        DIAGONAL_GRIP_MAX_RETRIES failures, clears build state
        and sends a recovery trajectory.

        Arguments
        ---------
        reason : str
            Human-readable description of the grip failure.
        """
        ctx = self._pickup_context

        if self._diagonal_retries < DIAGONAL_GRIP_MAX_RETRIES:
            self._diagonal_retries += 1
            new_roll = ctx['pickup_roll'] + pi / 4
            ctx['pickup_roll'] = new_roll
            self.logger.info(
                f"Bad grip detected ({reason}), "
                f"re-gripping attempt "
                f"{self._diagonal_retries}/"
                f"{DIAGONAL_GRIP_MAX_RETRIES}"
            )
            regrip_states = self.structure.plan_regrip(
                ctx['p_pick'], new_roll,
            )
            request_id = self._send_ik_request(
                regrip_states, IKRequestMsg.REQUEST_PRIMARY
            )
            self._primary_ik_id = request_id
            self._primary_ik_data = {
                'obj': ctx.get('obj'),
                'trajectory_states': regrip_states,
                'phase': 'grasp',
            }
            return

        self.logger.warning(
            f"Bad grip persists after "
            f"{DIAGONAL_GRIP_MAX_RETRIES} retries ({reason}), "
            f"aborting to Q_READY"
        )
        self.clear_build_state()
        recovery_states = self._build_recovery_states(self._last_q)
        self._publish_trajectory(
            recovery_states, TrajectoryCommandMsg.COMMAND_REPLACE
        )
        self.executing_trajectory = True

    def handle_low_grip(self, reason: str) -> None:
        """Handle low grip: nudge pick position outward and re-grip.

        Nudges the pick position 1 cm radially outward from the base
        motor on each retry.

        Arguments
        ---------
        reason : str
            Human-readable description of the grip failure.
        """
        ctx = self._pickup_context

        if self._diagonal_retries < DIAGONAL_GRIP_MAX_RETRIES:
            self._diagonal_retries += 1

            # Nudge 1 cm radially outward from base.  p is a
            # reference to ctx['p_pick'] so nudges stack.
            p = ctx['p_pick']
            d = p[:2] - BASE_MOTOR_POS[:2]
            d_hat = d / np.linalg.norm(d)
            p[:2] += d_hat * 0.01  # 1 cm outward

            self.logger.info(
                f"Low grip ({reason}), nudging 1cm outward to "
                f"({p[0]:.3f}, {p[1]:.3f}), "
                f"attempt {self._diagonal_retries}/"
                f"{DIAGONAL_GRIP_MAX_RETRIES}"
            )
            regrip_states = self.structure.plan_regrip(
                ctx['p_pick'], ctx['pickup_roll']
            )
            request_id = self._send_ik_request(
                regrip_states, IKRequestMsg.REQUEST_PRIMARY
            )
            self._primary_ik_id = request_id
            self._primary_ik_data = {
                'obj': ctx.get('obj'),
                'trajectory_states': regrip_states,
                'phase': 'grasp',
            }
            return

        self.logger.warning(
            f"Low grip persists after "
            f"{DIAGONAL_GRIP_MAX_RETRIES} retries ({reason}), "
            f"aborting to Q_READY"
        )
        self.clear_build_state()
        recovery_states = self._build_recovery_states(self._last_q)
        self._publish_trajectory(
            recovery_states, TrajectoryCommandMsg.COMMAND_REPLACE
        )
        self.executing_trajectory = True

    # ── Phase 2: Approach ─────────────────────────────────────────────

    def proceed_to_approach(self) -> None:
        """Compute placement roll and send approach IK request.

        Called after a successful grip check (or when visual check
        is disabled).  Determines which mating faces the target cell
        has and selects a placement roll that avoids obstruction.
        """
        ctx = self._pickup_context
        self._diagonal_retries = 0
        row, col, layer = ctx['target_cell']

        mating_faces = self.structure.get_horizontal_mating_faces(
            row, col, layer,
        )
        placement_roll = self.structure.compute_placement_roll(
            mating_faces, ctx['pickup_roll']
        )
        ctx['placement_roll'] = placement_roll

        if mating_faces:
            self.logger.debug(
                f"Mating faces at ({row},{col},{layer}): "
                f"{mating_faces}, "
                f"placement_roll={placement_roll:.3f}"
            )

        self.logger.info(
            f"Grasp OK, proceeding to approach phase "
            f"at roll {placement_roll:.3f}"
        )
        approach_states = self.structure.plan_approach(
            ctx['target_cell'], placement_roll
        )
        request_id = self._send_ik_request(
            approach_states, IKRequestMsg.REQUEST_PRIMARY
        )
        self._primary_ik_id = request_id
        self._primary_ik_data = {
            'obj': ctx.get('obj'),
            'trajectory_states': approach_states,
            'phase': 'approach',
        }

    def on_approach_complete(self) -> None:
        """Handle approach completion: plan the place phase."""
        ctx = self._pickup_context
        row, col, layer = ctx['target_cell']
        placement_roll = ctx['placement_roll']

        place_states = self.structure.plan_placement(
            row, col, layer, placement_roll,
        )
        request_id = self._send_ik_request(
            place_states, IKRequestMsg.REQUEST_PRIMARY
        )
        self._primary_ik_id = request_id
        self._primary_ik_data = {
            'obj': ctx.get('obj'),
            'trajectory_states': place_states,
            'phase': 'place',
        }

    # ── Phase 3: Place ────────────────────────────────────────────────

    def on_place_complete(self) -> None:
        """Handle place completion: confirm block and process next."""
        self.logger.info(
            "Place phase complete, confirming block placement"
        )
        self.structure.confirm_block_placed()
        self.pending_placement = None
        self._build_phase = None
        self._pickup_context = None
        self._diagonal_retries = 0
        self.process_next_object()

    # ── IK response handling ──────────────────────────────────────────

    def on_ik_response(
        self,
        request_id: str,
        request_type: int,
        success: bool,
        q_solutions: list[float],
    ) -> None:
        """Handle IK solutions and dispatch by build phase.

        Fills solved joint angles into trajectory states, then
        publishes the trajectory for the current phase.

        Arguments
        ---------
        request_id : str
            The IK request identifier.
        request_type : int
            IKRequestMsg.REQUEST_PRIMARY or similar.
        success : bool
            Whether the IK solver found a valid solution.
        q_solutions : list[float]
            Flat list of solved joint angles.
        """
        if request_type == IKRequestMsg.REQUEST_PRIMARY:
            if request_id != self._primary_ik_id:
                self.logger.info(
                    f"Discarding stale primary IK response "
                    f"{request_id}"
                )
                return
            if not success:
                self.logger.error(
                    f"Primary IK request {request_id} failed"
                )
                self._primary_ik_id = None
                self._primary_ik_data = None
                self.clear_build_state()
                self.process_next_object()
                return

            data = self._primary_ik_data
            self._primary_ik_id = None
            self._primary_ik_data = None

            trajectory_states = data['trajectory_states']
            obj = data['obj']
            phase = data.get('phase')

            apply_ik_solutions(trajectory_states, q_solutions)

            if phase == 'grasp':
                self._build_phase = 'grasp'
                self._publish_trajectory(
                    trajectory_states,
                    TrajectoryCommandMsg.COMMAND_REPLACE,
                )
                self.executing_trajectory = True

                grace_duration = sum(
                    (s.min_duration or 0)
                    + s.delay_before + s.delay_after
                    for s in trajectory_states
                )
                self._validation_grace_until = (
                    self._get_t() + grace_duration
                )
                self.compute_occlusion_footprint(trajectory_states)

                self.logger.info(
                    f"Grasp phase: published "
                    f"{len(trajectory_states)} states"
                )

            elif phase == 'approach':
                self._build_phase = 'approach'
                self._publish_trajectory(
                    trajectory_states,
                    TrajectoryCommandMsg.COMMAND_REPLACE,
                )
                self.executing_trajectory = True
                self.logger.info(
                    f"Approach phase: published "
                    f"{len(trajectory_states)} states"
                )

            elif phase == 'place':
                self._build_phase = 'place'
                self.pending_placement = (
                    obj.obj_type if obj is not None else None
                )
                self._publish_trajectory(
                    trajectory_states,
                    TrajectoryCommandMsg.COMMAND_REPLACE,
                )
                self.executing_trajectory = True
                self.logger.info(
                    f"Place phase: published "
                    f"{len(trajectory_states)} states"
                )
        else:
            self.logger.warn(
                f"Unknown IK response type {request_type}, "
                f"discarding"
            )

    # ── State management ──────────────────────────────────────────────

    def clear_build_state(self) -> None:
        """Reset all 3-phase build state for recovery or restart."""
        self._build_phase = None
        self._pickup_context = None
        self._diagonal_retries = 0
        self.pending_placement = None
        self.pending_objects = []
        self.occlusion_footprint = []
        self._primary_ik_id = None
        self._primary_ik_data = None

    # ── Contact / grip failure recovery ───────────────────────────────

    def on_contact(self, current_q=None) -> None:
        """Clear state and send recovery trajectory on collision.

        Arguments
        ---------
        current_q : np.ndarray or None
            Current joint angles (used to keep base orientation
            during recovery).
        """
        self._last_q = current_q
        self.clear_build_state()

        recovery_states = self._build_recovery_states(
            current_q, delay_before=COLLISION_WAIT_DURATION,
        )
        self._publish_trajectory(
            recovery_states, TrajectoryCommandMsg.COMMAND_REPLACE
        )
        self.executing_trajectory = True

    def on_grip_failure(
        self, gripper_position: float, current_q=None,
    ) -> None:
        """Handle grip failure: clear state and return to Q_READY.

        Only acts if GRIP_FAILURE_RECOVERY is enabled.

        Arguments
        ---------
        gripper_position : float
            Current gripper motor position (radians).
        current_q : np.ndarray or None
            Current joint angles.
        """
        if not GRIP_FAILURE_RECOVERY:
            self.logger.debug(
                "GRIP_FAILURE_RECOVERY disabled, ignoring."
            )
            return

        self._last_q = current_q
        self.clear_build_state()

        recovery_states = self._build_recovery_states(current_q)
        self._publish_trajectory(
            recovery_states, TrajectoryCommandMsg.COMMAND_REPLACE
        )
        self.executing_trajectory = True
        self.logger.info(
            "Grip failure recovery: returning to Q_READY"
        )

    # ── Queue validation ──────────────────────────────────────────────

    def validate_queue(
        self,
        current_detections: list[Object],
        verbose: bool = False,
    ) -> None:
        """Validate queued objects against current detections.

        Removes objects that have moved or disappeared, unless they
        are occluded by the arm's current trajectory footprint.

        Arguments
        ---------
        current_detections : list[Object]
            Pile blocks visible in the current frame.
        verbose : bool
            If True, log detailed per-object validation results.
        """
        to_remove = []
        if verbose:
            self.logger.info(
                f"Queue validation: {len(self.pending_objects)} "
                f"queued, {len(current_detections)} pile detections"
            )
        for queued_obj in self.pending_objects:
            qxy = queued_obj.center_xyz[:2]
            same_type = [
                d for d in current_detections
                if d.obj_type == queued_obj.obj_type
            ]

            if same_type:
                dists = [
                    np.linalg.norm(
                        np.array(d.center_xyz[:2]) - np.array(qxy)
                    )
                    for d in same_type
                ]
                min_dist = min(dists)
                if min_dist > QUEUE_MOVEMENT_THRESHOLD:
                    occluded = self.is_in_occlusion_zone(qxy)
                    if not occluded:
                        to_remove.append(queued_obj)
                        if verbose:
                            self.logger.info(
                                f"  REMOVE "
                                f"{queued_obj.obj_type.name} "
                                f"({qxy[0]:.3f}, {qxy[1]:.3f}):"
                                f" {len(same_type)} same-type "
                                f"detected, "
                                f"nearest={min_dist:.3f}m "
                                f"> threshold="
                                f"{QUEUE_MOVEMENT_THRESHOLD}m"
                                f", not occluded"
                            )
                    else:
                        if verbose:
                            self.logger.info(
                                f"  KEEP "
                                f"{queued_obj.obj_type.name} "
                                f"({qxy[0]:.3f}, {qxy[1]:.3f}):"
                                f" {len(same_type)} same-type "
                                f"detected, "
                                f"nearest={min_dist:.3f}m "
                                f"> threshold, but "
                                f"OCCLUDED by arm"
                            )
                else:
                    if verbose:
                        self.logger.debug(
                            f"  KEEP "
                            f"{queued_obj.obj_type.name} "
                            f"({qxy[0]:.3f}, {qxy[1]:.3f}): "
                            f"matched at {min_dist:.3f}m "
                            f"<= {QUEUE_MOVEMENT_THRESHOLD}m"
                        )
            else:
                occluded = self.is_in_occlusion_zone(qxy)
                if not occluded:
                    to_remove.append(queued_obj)
                    if verbose:
                        self.logger.info(
                            f"  REMOVE "
                            f"{queued_obj.obj_type.name} "
                            f"({qxy[0]:.3f}, {qxy[1]:.3f}): "
                            f"no same-type detected, "
                            f"not occluded"
                        )
                else:
                    if verbose:
                        self.logger.info(
                            f"  KEEP "
                            f"{queued_obj.obj_type.name} "
                            f"({qxy[0]:.3f}, {qxy[1]:.3f}): "
                            f"no same-type detected, "
                            f"but OCCLUDED by arm"
                        )

        for obj in to_remove:
            self.pending_objects.remove(obj)

    # ── Occlusion computation ─────────────────────────────────────────

    def compute_occlusion_footprint(
        self, trajectory_states: list[TrajectoryState],
    ) -> None:
        """Precompute arm XY occlusion zones from trajectory states.

        Runs forward kinematics on each waypoint to collect joint
        positions, then stores an (x, y, radius) circle for each
        unique joint location.

        Arguments
        ---------
        trajectory_states : list[TrajectoryState]
            Waypoints whose joint solutions define the arm path.
        """
        self.occlusion_footprint = []
        seen = set()

        for state in trajectory_states:
            q = state.final_state.q
            if q is None:
                continue
            joint_positions = self._fkin_all(q)

            for name, pos in joint_positions.items():
                x, y = float(pos[0]), float(pos[1])
                r = ARM_OCCLUSION_RADII.get(name, 0.025)
                key = (round(x, 3), round(y, 3))
                if key not in seen:
                    self.occlusion_footprint.append((x, y, r))
                    seen.add(key)

        self.logger.info(
            f"Occlusion footprint: "
            f"{len(self.occlusion_footprint)} circles"
        )

    def is_in_occlusion_zone(self, xy) -> bool:
        """Check if a 2D point falls within any arm occlusion circle.

        Arguments
        ---------
        xy : array-like
            2D point [x, y].

        Returns
        -------
        bool
            True if the point is occluded by the arm.
        """
        bx, by = xy[0], xy[1]
        for (cx, cy, r) in self.occlusion_footprint:
            if (bx - cx) ** 2 + (by - cy) ** 2 < r ** 2:
                return True
        return False

    # ── Private helpers ───────────────────────────────────────────────

    def _build_recovery_states(self, current_q, delay_before=0.0):
        """Build a recovery trajectory: lift in place, then Q_READY.

        Keeps the current base angle during the lift to avoid
        sweeping the arm across the workspace.

        Arguments
        ---------
        current_q : np.ndarray or None
            Current joint angles.  If None, lifts from Q_READY.
        delay_before : float
            Delay before the first recovery waypoint (seconds).

        Returns
        -------
        list[TrajectoryState]
            Two-state recovery trajectory.
        """
        q_lifted = Q_READY.copy()
        if (current_q is not None
                and len(current_q) == len(JOINT_NAMES)):
            q_lifted[0] = current_q[0]
        return [
            TrajectoryState(
                final_state=ManipulatorState(
                    q=q_lifted,
                    qd=np.zeros(len(JOINT_NAMES)),
                ),
                min_duration=DURATION / 2,
                delay_before=delay_before,
            ),
            TrajectoryState(
                final_state=ManipulatorState(
                    q=Q_READY.copy(),
                    qd=np.zeros(len(JOINT_NAMES)),
                ),
                min_duration=DURATION / 2,
            ),
        ]

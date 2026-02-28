"""
BuildPipeline: 3-phase build state machine extracted from BrainNode.

Coordinates the grasp -> approach -> place pipeline using callback functions
for ROS operations, keeping the pipeline decoupled from the ROS node.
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

# IK request/trajectory command constants — imported so callers can pass them
# and so the pipeline can reference them without the node.
from legobuilder_interfaces.msg import (
    IKRequestMsg,
    TrajectoryCommandMsg,
)


class BuildPipeline:
    """
    3-phase build state machine: grasp -> approach -> place.

    Receives callback functions for all ROS operations so it stays decoupled
    from the ROS node layer.
    """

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
        # Store callbacks
        self._send_ik_request = send_ik_request_fn
        self._publish_trajectory = publish_trajectory_fn
        self._request_grip_check = request_grip_check_fn
        self._create_timer = create_timer_fn
        self._destroy_timer = destroy_timer_fn
        self._get_t = get_t_fn
        self._fkin_all = fkin_all_fn

        # Domain objects
        self.structure = structure
        self.logger = logger

        # --- State variables (moved from BrainNode) ---
        self.executing_trajectory: bool = False
        self.pending_objects: list[Object] = []
        self.occlusion_footprint: list[tuple[float, float, float]] = []
        self._validation_grace_until: float = 0.0

        # 3-phase build state
        self._build_phase: str | None = None
        self._pickup_context: dict | None = None
        self._diagonal_retries: int = 0
        self.pending_placement: ObjectType | None = None

        # Last known joint state (for safe recovery trajectories)
        self._last_q: np.ndarray | None = None

        # Async IK tracking
        self._primary_ik_id: str | None = None
        self._primary_ik_data: dict | None = None

        # Visual grip check
        self._grip_check_counter: int = 0
        self._pending_grip_check_id: str | None = None
        self._grip_check_timer = None

    # ── Trajectory completion dispatch ────────────────────────────────

    def on_trajectory_complete(self, states_executed: int) -> None:
        """Dispatch trajectory completion to the appropriate phase handler."""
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
            # Recovery trajectory completed -- try next object
            self.process_next_object()

    # ── Phase 1: Grasp ────────────────────────────────────────────────

    def on_grasp_complete(self) -> None:
        """Handle grasp phase completion: visual grip check, then proceed to approach."""
        if VISUAL_GRIP_CHECK:
            request_id = self._request_grip_check()
            if request_id is not None:
                self._pending_grip_check_id = request_id
                self.logger.info(f"Sent visual grip check request {request_id}")

                from legobuilder.config import GRIP_CHECK_TIMEOUT
                self._grip_check_timer = self._create_timer(
                    GRIP_CHECK_TIMEOUT, self.on_grip_check_timeout
                )
                return

        # No visual check available -- proceed directly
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
        """
        Handle grip quality response from detector.

        The GripCheckResponseMsg constants are passed as parameters to avoid
        importing ROS message types into this module's logic paths.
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
            self.logger.warn("No EE frame for visual grip check, proceeding anyway")
            self.proceed_to_approach()
            return

        if quality == GRIP_LOW:
            self.handle_low_grip(f"visual check (quality={quality})")
            return

        is_bad = quality in (GRIP_DIAGONAL, GRIP_PARTIAL, GRIP_HIGH)
        if is_bad:
            self.handle_bad_grip(f"visual check (quality={quality})")
            return

        self.proceed_to_approach()

    def on_grip_check_timeout(self) -> None:
        """Timer callback: visual grip check timed out."""
        if self._pending_grip_check_id is not None:
            self.logger.warn(
                f"Grip check {self._pending_grip_check_id} timed out, proceeding anyway"
            )
            self._pending_grip_check_id = None
        if self._grip_check_timer is not None:
            self._grip_check_timer.cancel()
            self._destroy_timer(self._grip_check_timer)
            self._grip_check_timer = None
        self.proceed_to_approach()

    def handle_bad_grip(self, reason: str) -> None:
        """Handle bad grip: re-grip or abort."""
        ctx = self._pickup_context

        if self._diagonal_retries < DIAGONAL_GRIP_MAX_RETRIES:
            self._diagonal_retries += 1
            new_roll = ctx['pickup_roll'] + pi / 4
            ctx['pickup_roll'] = new_roll
            self.logger.info(
                f"Bad grip detected ({reason}), "
                f"re-gripping attempt {self._diagonal_retries}/{DIAGONAL_GRIP_MAX_RETRIES}"
            )
            regrip_states = self.structure.plan_regrip(ctx['p_pick'], new_roll)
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
            f"Bad grip persists after {DIAGONAL_GRIP_MAX_RETRIES} retries ({reason}), "
            f"aborting to Q_READY"
        )
        self.clear_build_state()
        recovery_states = self._build_recovery_states(self._last_q)
        self._publish_trajectory(
            recovery_states, TrajectoryCommandMsg.COMMAND_REPLACE
        )
        self.executing_trajectory = True

    def handle_low_grip(self, reason: str) -> None:
        """Handle low grip: nudge pick position 1cm radially outward and re-grip."""
        ctx = self._pickup_context

        if self._diagonal_retries < DIAGONAL_GRIP_MAX_RETRIES:
            self._diagonal_retries += 1

            # Nudge pick position 1cm radially outward from base.
            # NOTE: p is a reference to ctx['p_pick'], so this mutates
            # in place — nudges stack on each retry.
            p = ctx['p_pick']
            d = p[:2] - BASE_MOTOR_POS[:2]
            d_hat = d / np.linalg.norm(d)
            p[:2] += d_hat * 0.01

            self.logger.info(
                f"Low grip ({reason}), nudging 1cm outward to "
                f"({p[0]:.3f}, {p[1]:.3f}), "
                f"attempt {self._diagonal_retries}/{DIAGONAL_GRIP_MAX_RETRIES}"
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
            f"Low grip persists after {DIAGONAL_GRIP_MAX_RETRIES} retries ({reason}), "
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
        """Grip is good -- compute placement roll and proceed to approach phase."""
        ctx = self._pickup_context
        self._diagonal_retries = 0
        row, col, layer = ctx['target_cell']

        # Compute placement roll now so the arm arrives already at the correct angle
        mating_faces = self.structure.get_horizontal_mating_faces(row, col, layer)
        placement_roll = self.structure.compute_placement_roll(
            mating_faces, ctx['pickup_roll']
        )
        ctx['placement_roll'] = placement_roll

        if mating_faces:
            self.logger.debug(
                f"Mating faces at ({row},{col},{layer}): {mating_faces}, "
                f"placement_roll={placement_roll:.3f}"
            )

        self.logger.info(f"Grasp OK, proceeding to approach phase at roll {placement_roll:.3f}")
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
        """Handle approach phase completion: plan place phase."""
        ctx = self._pickup_context
        row, col, layer = ctx['target_cell']
        placement_roll = ctx['placement_roll']

        place_states = self.structure.plan_placement(row, col, layer, placement_roll)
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
        """Handle place phase completion: confirm block and process next object."""
        self.logger.info("Place phase complete, confirming block placement")
        self.structure.confirm_block_placed()
        self.pending_placement = None
        self._build_phase = None
        self._pickup_context = None
        self._diagonal_retries = 0
        self.process_next_object()

    # ── State management ──────────────────────────────────────────────

    def clear_build_state(self) -> None:
        """Clear all 3-phase build state (used during recovery)."""
        self._build_phase = None
        self._pickup_context = None
        self._diagonal_retries = 0
        self.pending_placement = None
        self.pending_objects = []
        self.occlusion_footprint = []
        self._primary_ik_id = None
        self._primary_ik_data = None

    # ── Contact / Grip failure recovery ───────────────────────────────

    def _build_recovery_states(self, current_q, delay_before=0.0):
        """Lift arm in place (base stays), then go to Q_READY."""
        q_lifted = Q_READY.copy()
        if current_q is not None and len(current_q) == len(JOINT_NAMES):
            q_lifted[0] = current_q[0]  # Keep current base angle
        return [
            TrajectoryState(
                final_state=ManipulatorState(
                    q=q_lifted, qd=np.zeros(len(JOINT_NAMES))),
                min_duration=DURATION / 2,
                delay_before=delay_before,
            ),
            TrajectoryState(
                final_state=ManipulatorState(
                    q=Q_READY.copy(), qd=np.zeros(len(JOINT_NAMES))),
                min_duration=DURATION / 2,
            ),
        ]

    def on_contact(self, current_q=None) -> None:
        """Clear state and send recovery trajectory on contact/collision."""
        self._last_q = current_q
        self.clear_build_state()

        recovery_states = self._build_recovery_states(
            current_q, delay_before=COLLISION_WAIT_DURATION)
        self._publish_trajectory(
            recovery_states, TrajectoryCommandMsg.COMMAND_REPLACE
        )
        self.executing_trajectory = True

    def on_grip_failure(self, gripper_position: float, current_q=None) -> None:
        """If recovery enabled, clear state and go to Q_READY."""
        if not GRIP_FAILURE_RECOVERY:
            self.logger.debug("GRIP_FAILURE_RECOVERY disabled, ignoring.")
            return

        self._last_q = current_q
        self.clear_build_state()

        recovery_states = self._build_recovery_states(current_q)
        self._publish_trajectory(
            recovery_states, TrajectoryCommandMsg.COMMAND_REPLACE
        )
        self.executing_trajectory = True
        self.logger.info("Grip failure recovery: returning to Q_READY")

    # ── Detection entry point ─────────────────────────────────────────

    def on_new_detections(
        self,
        detected_objects: list[Object],
        is_manipulator_online: bool,
    ) -> None:
        """
        Entry point from recv_contours after perception pipeline runs.

        Receives ALL detected objects (before pile filtering) and handles:
        manipulator online check, empty check, structure None check,
        pile filtering, queue management, and dispatch.
        """
        if not is_manipulator_online:
            return

        if not detected_objects:
            if self.executing_trajectory and self._get_t() >= self._validation_grace_until:
                self.validate_queue([])
            return

        if self.structure is None:
            return

        # Filter to only pile blocks (right side of robot)
        detected_pile = [
            obj for obj in detected_objects
            if obj.center_xyz[0] > PILE_X_MIN and obj.obj_type.is_block()
        ]

        if self.executing_trajectory or self._primary_ik_id is not None:
            # Actively executing or waiting for IK -- validate queue after grace period
            if self._get_t() >= self._validation_grace_until:
                self.validate_queue(detected_pile)
        else:
            if not detected_pile:
                return

            self.logger.info(f"Detected {len(detected_pile)} pile blocks")
            type_counts = defaultdict(int)
            for obj in detected_pile:
                type_counts[obj.obj_type] += 1
            for obj_type, count in type_counts.items():
                self.logger.info(f"  {obj_type.name}: {count}")

            self.pending_objects = detected_pile.copy()
            self.process_next_object()

    # ── Object processing ─────────────────────────────────────────────

    def process_next_object(self) -> None:
        """
        Process the next pending object using the 3-phase build flow.
        Plans grasp phase and sends an async IK request (returns immediately).
        """
        if not self.pending_objects:
            self.executing_trajectory = False
            self.occlusion_footprint = []
            return

        # Plan grasp phase (object selection + 4 pick states)
        result = self.structure.plan_grasp(detected_objects=self.pending_objects)
        obj, grasp_states, context = result
        if obj is None or grasp_states is None:
            self.executing_trajectory = False
            self.occlusion_footprint = []
            return

        # Remove the selected object from pending queue to avoid re-processing
        if obj in self.pending_objects:
            self.pending_objects.remove(obj)

        self.logger.info(
            f"Processing {obj.obj_type.name}"
            f" at ({obj.center_xyz[0]:.3f}, {obj.center_xyz[1]:.3f})"
        )

        # Store context for later phases
        context['obj'] = obj
        self._pickup_context = context
        self._diagonal_retries = 0

        # Send async IK request for grasp phase
        request_id = self._send_ik_request(
            grasp_states, IKRequestMsg.REQUEST_PRIMARY
        )
        self._primary_ik_id = request_id
        self._primary_ik_data = {
            'obj': obj,
            'trajectory_states': grasp_states,
            'phase': 'grasp',
        }
        self.logger.info(f"Sent grasp IK request {request_id} for {obj.obj_type.name}")

    # ── IK response handling ──────────────────────────────────────────

    def on_ik_response(
        self,
        request_id: str,
        request_type: int,
        success: bool,
        q_solutions: list[float],
    ) -> None:
        """Handle IK solutions and dispatch by phase."""
        if request_type == IKRequestMsg.REQUEST_PRIMARY:
            if request_id != self._primary_ik_id:
                self.logger.info(f"Discarding stale primary IK response {request_id}")
                return
            if not success:
                self.logger.error(f"Primary IK request {request_id} failed")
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

            # Fill in solved joint angles
            apply_ik_solutions(trajectory_states, q_solutions)

            if phase == 'grasp':
                self._build_phase = 'grasp'
                self._publish_trajectory(
                    trajectory_states, TrajectoryCommandMsg.COMMAND_REPLACE
                )
                self.executing_trajectory = True

                # Grace period + occlusion covers grasp phase only
                grace_duration = sum(
                    (s.min_duration or 0) + s.delay_before + s.delay_after
                    for s in trajectory_states
                )
                self._validation_grace_until = self._get_t() + grace_duration
                self.compute_occlusion_footprint(trajectory_states)

                self.logger.info(
                    f"Grasp phase: published {len(trajectory_states)} states"
                )

            elif phase == 'approach':
                self._build_phase = 'approach'
                self._publish_trajectory(
                    trajectory_states, TrajectoryCommandMsg.COMMAND_REPLACE
                )
                self.executing_trajectory = True
                self.logger.info(
                    f"Approach phase: published {len(trajectory_states)} states"
                )

            elif phase == 'place':
                self._build_phase = 'place'
                self.pending_placement = obj.obj_type if obj is not None else None
                self._publish_trajectory(
                    trajectory_states, TrajectoryCommandMsg.COMMAND_REPLACE
                )
                self.executing_trajectory = True
                self.logger.info(
                    f"Place phase: published {len(trajectory_states)} states"
                )
        else:
            self.logger.warn(f"Unknown IK response type {request_type}, discarding")

    # ── Queue validation ──────────────────────────────────────────────

    def validate_queue(
        self,
        current_detections: list[Object],
        verbose: bool = False,
    ) -> None:
        """
        Validate queued objects against current detections.
        Removes objects that have moved or disappeared (unless occluded by the arm).
        """
        to_remove = []
        if verbose:
            self.logger.info(
                f"Queue validation: {len(self.pending_objects)} queued, "
                f"{len(current_detections)} pile detections"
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
                                f"  REMOVE {queued_obj.obj_type.name} ({qxy[0]:.3f}, {qxy[1]:.3f}): "
                                f"{len(same_type)} same-type detected, nearest={min_dist:.3f}m "
                                f"> threshold={QUEUE_MOVEMENT_THRESHOLD}m, not occluded"
                            )
                    else:
                        if verbose:
                            self.logger.info(
                                f"  KEEP {queued_obj.obj_type.name} ({qxy[0]:.3f}, {qxy[1]:.3f}): "
                                f"{len(same_type)} same-type detected, nearest={min_dist:.3f}m "
                                f"> threshold, but OCCLUDED by arm"
                            )
                else:
                    if verbose:
                        self.logger.debug(
                            f"  KEEP {queued_obj.obj_type.name} ({qxy[0]:.3f}, {qxy[1]:.3f}): "
                            f"matched at {min_dist:.3f}m <= {QUEUE_MOVEMENT_THRESHOLD}m"
                        )
            else:
                occluded = self.is_in_occlusion_zone(qxy)
                if not occluded:
                    to_remove.append(queued_obj)
                    if verbose:
                        self.logger.info(
                            f"  REMOVE {queued_obj.obj_type.name} ({qxy[0]:.3f}, {qxy[1]:.3f}): "
                            f"no same-type detected, not occluded"
                        )
                else:
                    if verbose:
                        self.logger.info(
                            f"  KEEP {queued_obj.obj_type.name} ({qxy[0]:.3f}, {qxy[1]:.3f}): "
                            f"no same-type detected, but OCCLUDED by arm"
                        )

        for obj in to_remove:
            self.pending_objects.remove(obj)

    # ── Occlusion computation ─────────────────────────────────────────

    def compute_occlusion_footprint(
        self, trajectory_states: list[TrajectoryState]
    ) -> None:
        """Precompute arm XY occlusion zones from all trajectory states."""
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
            f"Occlusion footprint: {len(self.occlusion_footprint)} circles"
        )

    def is_in_occlusion_zone(self, xy) -> bool:
        """Check if a 2D point is within any arm occlusion circle."""
        bx, by = xy[0], xy[1]
        for (cx, cy, r) in self.occlusion_footprint:
            if (bx - cx) ** 2 + (by - cy) ** 2 < r ** 2:
                return True
        return False

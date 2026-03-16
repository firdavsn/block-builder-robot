"""Idle gesture management -- scan/chomp cycle coordination.

Manages the idle scan-then-chomp animation cycle as a sequential
state machine.  Follows the callback-injection pattern: receives
injected functions for ROS operations -- no ROS imports.

States: INACTIVE -> MOVE_TO_SCAN -> SCANNING -> MOVE_TO_CHOMP -> CHOMPING
        (CHOMPING loops back to MOVE_TO_SCAN; stop_idle() from any state -> INACTIVE)
"""

from typing import Callable, Optional

import numpy as np

from legobuilder.kinematics.trajectory import TrajectoryState
from legobuilder.kinematics.block_manipulator import ManipulatorState
from legobuilder.config import (
    Q_SCAN, Q_CHOMP, DURATION,
    IDLE_CHOMP_BURST_COUNT, IDLE_CHOMP_DURATION,
    IDLE_CHOMP_PAUSE, IDLE_CHOMP_CLOSED_RAD,
    GRIPPER_JOINT_INDEX, GRIPPER_MOTOR_OPEN_RAD,
)
from legobuilder_interfaces.msg import TrajectoryCommandMsg


class GestureManager:
    """Sequential state machine for idle scan-chomp gesture cycle.

    Replaces the dual-timer idle approach with a clean sequential flow:
    scan at Q_SCAN, move to Q_CHOMP, burst chomp, repeat.

    Parameters
    ----------
    publish_trajectory_fn : Callable
        Publishes a list of TrajectoryState with a command type.
    create_timer_fn : Callable
        Creates a one-shot timer (delay_seconds, callback) -> timer handle.
    destroy_timer_fn : Callable
        Destroys a timer by handle.
    get_t_fn : Callable
        Returns current time in seconds.
    scanner : StructureScanner or None
        Scanner instance for idle structure scans.
    logger
        Logger instance for status messages.
    scan_result_callback : Callable or None
        Optional callback invoked with scan result before transitioning
        to chomp. Allows BuildPipeline to process scan results (update
        placed_grid, find unassigned blocks). If the callback calls
        stop_idle(), the subsequent chomp transition is guarded.
    """

    # States
    INACTIVE = 'inactive'
    MOVE_TO_SCAN = 'move_to_scan'
    SCANNING = 'scanning'
    MOVE_TO_CHOMP = 'move_to_chomp'
    CHOMPING = 'chomping'

    def __init__(
        self,
        publish_trajectory_fn: Callable,
        create_timer_fn: Callable,
        destroy_timer_fn: Callable,
        get_t_fn: Callable,
        scanner,
        logger,
        scan_result_callback: Optional[Callable] = None,
    ):
        self._publish_trajectory = publish_trajectory_fn
        self._create_timer = create_timer_fn
        self._destroy_timer = destroy_timer_fn
        self._get_t = get_t_fn
        self._scanner = scanner
        self.logger = logger
        self._scan_result_callback = scan_result_callback

        self._state: str = self.INACTIVE
        self._timer = None

    # ── Public API ────────────────────────────────────────────────────

    @property
    def state(self) -> str:
        """Current state of the gesture manager."""
        return self._state

    def start_idle(self) -> None:
        """Begin idle scan-chomp cycle.

        Only starts if currently INACTIVE. Transitions to MOVE_TO_SCAN
        and publishes trajectory to Q_SCAN.
        """
        if self._state != self.INACTIVE:
            return
        self.logger.info("GestureManager: starting idle cycle")
        self._transition_to_move_to_scan()

    def stop_idle(self) -> None:
        """Immediately cancel all idle activity from any state.

        Cancels all timers, resets scanner if active, and returns to
        INACTIVE. Does NOT publish any trajectory -- lets the pipeline
        take over from the current joint state.
        """
        self._cancel_all_timers()
        if self._scanner is not None and self._scanner.is_active:
            self._scanner.reset()
        self._state = self.INACTIVE

    # ── State Transitions (internal) ─────────────────────────────────

    _IDLE_MOVE_DURATION = DURATION / 2

    def _transition_to_move_to_scan(self) -> None:
        """Publish trajectory to Q_SCAN and set timer for arrival."""
        states = [
            TrajectoryState(
                final_state=ManipulatorState(q=Q_SCAN.copy()),
                min_duration=self._IDLE_MOVE_DURATION,
            )
        ]
        self._publish_trajectory(states, TrajectoryCommandMsg.COMMAND_REPLACE)
        self._state = self.MOVE_TO_SCAN
        self._set_timer(self._IDLE_MOVE_DURATION, self._on_at_scan_pose)

    def _on_at_scan_pose(self) -> None:
        """Timer callback: arrived at Q_SCAN, start scanning."""
        self._cancel_all_timers()
        if self._state != self.MOVE_TO_SCAN:
            return  # stale callback guard
        self._state = self.SCANNING
        self.logger.info("GestureManager: at scan pose, starting scan")
        self._scanner.start_scan(
            on_result=self._on_scan_result,
            skip_orbit=True,
        )

    def _on_scan_result(self, result) -> None:
        """Scanner callback: scan complete, relay result and move to chomp."""
        if self._state != self.SCANNING:
            return  # guard against callback after stop_idle
        self.logger.info("GestureManager: scan complete, moving to chomp")
        # Relay result to pipeline before transitioning
        if self._scan_result_callback is not None:
            self._scan_result_callback(result)
        # Check if callback called stop_idle()
        if self._state != self.SCANNING:
            return
        self._transition_to_move_to_chomp()

    def _transition_to_move_to_chomp(self) -> None:
        """Publish trajectory to Q_CHOMP and set timer for arrival."""
        states = [
            TrajectoryState(
                final_state=ManipulatorState(q=Q_CHOMP.copy()),
                min_duration=self._IDLE_MOVE_DURATION,
            )
        ]
        self._publish_trajectory(states, TrajectoryCommandMsg.COMMAND_REPLACE)
        self._state = self.MOVE_TO_CHOMP
        self._set_timer(self._IDLE_MOVE_DURATION, self._on_at_chomp_pose)

    def _on_at_chomp_pose(self) -> None:
        """Timer callback: arrived at Q_CHOMP, start chomping."""
        self._cancel_all_timers()
        if self._state != self.MOVE_TO_CHOMP:
            return  # stale callback guard
        self._state = self.CHOMPING
        self.logger.info("GestureManager: at chomp pose, starting burst")
        burst = self._build_chomp_burst()
        self._publish_trajectory(burst, TrajectoryCommandMsg.COMMAND_REPLACE)
        # Timer for burst duration + pause before cycling back
        burst_duration = IDLE_CHOMP_BURST_COUNT * 2 * IDLE_CHOMP_DURATION
        total_delay = burst_duration + IDLE_CHOMP_PAUSE
        self._set_timer(total_delay, self._on_chomp_complete)

    def _build_chomp_burst(self) -> list:
        """Build chomp burst trajectory at Q_CHOMP.

        Returns a list of TrajectoryState alternating between closed
        and open gripper positions for IDLE_CHOMP_BURST_COUNT cycles.
        """
        states = []
        for _ in range(IDLE_CHOMP_BURST_COUNT):
            q_closed = Q_CHOMP.copy()
            q_closed[GRIPPER_JOINT_INDEX] = IDLE_CHOMP_CLOSED_RAD
            states.append(TrajectoryState(
                final_state=ManipulatorState(q=q_closed, gripper_open=False),
                min_duration=IDLE_CHOMP_DURATION,
            ))
            q_open = Q_CHOMP.copy()
            q_open[GRIPPER_JOINT_INDEX] = GRIPPER_MOTOR_OPEN_RAD
            states.append(TrajectoryState(
                final_state=ManipulatorState(q=q_open, gripper_open=True),
                min_duration=IDLE_CHOMP_DURATION,
            ))
        return states

    def _on_chomp_complete(self) -> None:
        """Timer callback: chomp burst finished, cycle back to scan."""
        self._cancel_all_timers()
        if self._state != self.CHOMPING:
            return  # stale callback guard
        self.logger.info("GestureManager: chomp complete, cycling back to scan")
        self._transition_to_move_to_scan()

    # ── Timer Management ─────────────────────────────────────────────

    def _set_timer(self, delay: float, callback: Callable) -> None:
        """Create a one-shot timer, cancelling any existing one first."""
        self._cancel_all_timers()
        self._timer = self._create_timer(delay, callback)

    def _cancel_all_timers(self) -> None:
        """Destroy the current timer if one exists."""
        if self._timer is not None:
            self._destroy_timer(self._timer)
            self._timer = None

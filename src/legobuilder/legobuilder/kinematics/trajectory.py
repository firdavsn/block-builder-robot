from rclpy.node import Node

import numpy as np
from dataclasses import dataclass
from enum import Enum
from collections import deque

from legobuilder.kinematics.trajectory_utils import goto5, spline5, spline
from legobuilder.kinematics.kinematic_chain import KinematicChain
from legobuilder.config import Q_READY, LAMBDA

class P_OR_Q(Enum):
    P = 0
    Q = 1

@dataclass
class TrajectoryState:
    mode: P_OR_Q
    q: np.ndarray = None        # final joint angles
    p: np.ndarray = None        # final x, y, z
    qd: np.ndarray = None       # final joint velocities
    pd: np.ndarray = None       # final linear velocities
    q_init: np.ndarray = None   # initial joint angles
    qd_init: np.ndarray = None  # initial joint velocities
    min_duration: float = None  # secs
    delay_before: float = 0.0   # secs
    delay_after: float  = 0.0   # secs
    t_at_start: float   = None  # secs (includes delay_before)
    t_at_end: float     = None  # secs (includes delay_after)


class Trajectory:
    def __init__(
        self, 
        node: Node, 
        q0: np.ndarray, 
        dt: float, 
        clock, 
        start_time, 
    ):
        self.node = node
        self.logger = node.get_logger()
        self.trajectory_states: deque[TrajectoryState] = deque([])
        self.dt = dt
        self.lambda_ = LAMBDA
        self.q0 = q0
        self.qd0 = np.zeros_like(q0)  # Initial velocity is zero
        self.pos_error = np.zeros(3)
        self.clock = clock
        self.start_time = start_time
        
    def get_t(self):
        now = self.clock.now()
        return (now - self.start_time).nanoseconds * 1e-9

    def _update_t_start_end(self, t: float):
        if not self.trajectory_states:
            return

        initial_t = self.trajectory_states[0].t_at_start
        running_duration = min(t, initial_t) if initial_t is not None else t
        for s in self.trajectory_states:
            s.t_at_start = running_duration
            s.t_at_end = running_duration + s.delay_before + s.min_duration + s.delay_after
            running_duration = s.t_at_end
        
    def add_state(
        self, 
        state: TrajectoryState,
        prioritize: bool = False,
    ):
        if not state:
            return
        
        # self.logger.info(f"Adding trajectory state: {state}")
        
        if prioritize:
            self.trajectory_states.appendleft(state)
        else:
            self.trajectory_states.append(state)
        self._update_t_start_end(t=self.get_t())

    def clear_states(self, q_curr: np.ndarray):
        self.trajectory_states = deque([])
        self.q0 = q_curr
        self.qd0 = np.zeros_like(q_curr)
        self.logger.info("Cleared all trajectory states. Holding current position.")

    def add_states(
        self, 
        states: list[TrajectoryState], 
        prioritize: bool = False,
    ):
        iterator = states if not prioritize else reversed(states)
        for state in iterator:
            self.add_state(state, prioritize=prioritize)

    def _pop_completed_states(self, t: float):
        while self.trajectory_states and t >= self.trajectory_states[0].t_at_end:
            popped_state = self.trajectory_states.popleft()
            self.q0 = popped_state.q
            self.qd0 = popped_state.qd if popped_state.qd is not None else np.zeros_like(self.q0)
            self.logger.info("Completed a trajectory state.")

    def _ensure_q_init(self, state: TrajectoryState):
        if state.q_init is None:
            state.q_init = self.q0

    def _ensure_qd_init(self, state: TrajectoryState):
        if state.qd_init is None:
            state.qd_init = self.qd0

    def get_update(
        self, 
        t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        self._pop_completed_states(t)
        
        # If queue is empty, hold the last known stable position (q0)
        if not self.trajectory_states:
            return self.q0, np.zeros_like(self.q0)

        state_curr = self.trajectory_states[0]
        
        # --- PHASE 1: DELAY BEFORE ---
        if t < state_curr.t_at_start + state_curr.delay_before:
            # We are waiting to start. Hold the previous position (q0).
            return self.q0, np.zeros_like(self.q0)

        self._ensure_q_init(state_curr)
        self._ensure_qd_init(state_curr)

        # --- PHASE 2: ACTIVE MOVEMENT ---
        if t <= state_curr.t_at_end - state_curr.delay_after:
            # Get final velocity (default to zero if not specified)
            qd_final = state_curr.qd if state_curr.qd is not None else np.zeros_like(state_curr.q)

            # Compute active trajectory using spline5 with velocity constraints
            # self.logger.info(f"state_curr.q: {state_curr.q}, state_curr.q_init: {state_curr.q_init}")
            q, qd = spline5(
                t - state_curr.t_at_start - state_curr.delay_before,
                state_curr.min_duration,
                state_curr.q_init,
                state_curr.q,
                state_curr.qd_init,
                qd_final,
                np.zeros_like(state_curr.q),  # a0 (zero initial acceleration)
                np.zeros_like(state_curr.q)   # af (zero final acceleration)
            )
            if t + self.dt >= state_curr.t_at_end - state_curr.delay_after:
                self.q0 = state_curr.q
                self.qd0 = qd_final
            return q, qd

        # --- PHASE 3: DELAY AFTER ---
        else:
            # Hold final position of current state
            return self.q0, np.zeros_like(self.q0)
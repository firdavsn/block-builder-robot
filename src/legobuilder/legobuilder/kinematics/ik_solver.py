"""Async IK solver ROS node for the legobuilder arm.

Runs in a separate process so that IK computation does not block
the brain's ROS executor (which would starve perception callbacks).
Supports preemption: a PRIMARY request aborts any in-progress
PRECOMPUTE solve.
"""

import threading
import csv
import rclpy
import numpy as np
from rclpy.node import Node
from std_msgs.msg import Bool

from legobuilder_interfaces.msg import IKRequestMsg, IKResponseMsg

from legobuilder.kinematics.kinematic_chain import KinematicChain
from legobuilder.kinematics.block_manipulator import (
    BlockManipulator, ManipulatorState,
)
from legobuilder.config import (
    JOINT_NAMES,
    HEARTBEAT_RATE,
    NUM_DOFS,
    USE_ERROR_MAP
)


# ── IKSolverNode ─────────────────────────────────────────────────────

class IKSolverNode(Node):
    """ROS node that solves IK requests on a background thread.

    Subscribes to brain/ik_request and publishes solved joint
    angles on ik_solver/ik_response.  Each solve runs in a
    daemon thread so the ROS executor remains responsive.  PRIMARY
    requests preempt any in-progress PRECOMPUTE via an abort event.

    Attributes
    ----------
    block_manipulator : BlockManipulator
        Manipulator wrapper used for IK solves.
    sub_request : Subscription
        Subscription to IKRequestMsg.
    pub_response : Publisher
        Publisher for IKResponseMsg.
    pub_heartbeat : Publisher
        Heartbeat publisher (Bool at HEARTBEAT_RATE Hz).
    offsets : dict[tuple[float, float], tuple[float, float]]
        Calibration error map loaded from offsets.csv.
    """

    # ── Lifecycle ────────────────────────────────────────────────────

    def __init__(self):
        """Initialize the IK solver node and kinematic chain."""
        super().__init__('ik_solver')
        self.logger = self.get_logger()

        tip_chain = KinematicChain(self, "world", "tip", JOINT_NAMES)
        self.block_manipulator = BlockManipulator(tip_chain)

        # ── IK request / response ────────────────────────────────
        self.sub_request = self.create_subscription(
            IKRequestMsg, 'brain/ik_request',
            self.recv_ik_request, 10,
        )
        self.pub_response = self.create_publisher(
            IKResponseMsg, 'ik_solver/ik_response', 10,
        )

        # Preemption: abort flag + serialization lock
        self._abort_event = threading.Event()
        self._solve_lock = threading.Lock()

        # ── Heartbeat ────────────────────────────────────────────
        self.pub_heartbeat = self.create_publisher(
            Bool, 'ik_solver/heartbeat', 10,
        )
        self.create_timer(
            1.0 / HEARTBEAT_RATE, self._heartbeat_tick,
        )

        self.logger.info("IK Solver node initialized and running...")

        self.offsets = {}
        if USE_ERROR_MAP:
            self.get_offsets()

    # ── Public API ───────────────────────────────────────────────────

    def get_offsets(self):
        """Load calibration error offsets from offsets.csv.

        Populates self.offsets with a mapping from (x, y) target
        positions to (offset_x, offset_y) corrections.
        """
        with open(
            'src/legobuilder/legobuilder/kinematics/offsets.csv', 'r'
        ) as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i == 0:
                    continue
                x, y, placed_x, placed_y = map(float, row)
                offset_x = x - placed_x
                offset_y = y - placed_y
                self.offsets[(x, y)] = (offset_x, offset_y)

    def apply_offsets(self, p):
        """Apply distance-weighted calibration offsets to position p.

        Computes an inverse-distance-weighted average of all known
        offsets and adds the result to the input position.

        Arguments
        ---------
        p : np.ndarray
            Target position [x, y, z].

        Returns
        -------
        np.ndarray
            Adjusted position [x_adj, y_adj, z].
        """
        x, y, _ = p
        distances = {}
        sum_weights = 0
        for (ox, oy), (offset_x, offset_y) in self.offsets.items():
            dist = np.sqrt((x - ox) ** 2 + (y - oy) ** 2)
            distances[(ox, oy)] = dist
            sum_weights += 1 / dist

        x_adj = x.copy()
        y_adj = y.copy()
        for (ox, oy), dist in distances.items():
            weight = (
                1 / dist / sum_weights if sum_weights > 0 else 0
            )
            offset_x, offset_y = self.offsets[(ox, oy)]
            x_adj += weight * offset_x
            y_adj += weight * offset_y
        return np.array([x_adj, y_adj, p[2]])

    # ── Callbacks ────────────────────────────────────────────────────

    def recv_ik_request(self, msg: IKRequestMsg):
        """Handle an incoming IK request.

        PRIMARY requests set the abort event to preempt any
        in-progress PRECOMPUTE.  The actual solve runs in a
        background daemon thread.

        Arguments
        ---------
        msg : IKRequestMsg
            Request containing waypoints, target positions, tilts,
            rolls, and gripper states.
        """
        req_type_str = (
            "PRIMARY"
            if msg.request_type == IKRequestMsg.REQUEST_PRIMARY
            else "PRECOMPUTE"
        )
        self.logger.debug(
            f"[RECV ik_request] id={msg.request_id} "
            f"type={req_type_str} "
            f"waypoints={len(msg.needs_ik)}"
        )

        if msg.request_type == IKRequestMsg.REQUEST_PRIMARY:
            self._abort_event.set()

        threading.Thread(
            target=self._solve_ik, args=(msg,), daemon=True
        ).start()

    # ── Private Helpers ──────────────────────────────────────────────

    def _heartbeat_tick(self):
        """Publish a heartbeat message."""
        self.pub_heartbeat.publish(Bool(data=True))

    def _solve_ik(self, msg: IKRequestMsg):
        """Solve IK for all waypoints in the request.

        Runs under _solve_lock to serialize concurrent solves.
        PRECOMPUTE requests check _abort_event between waypoints
        and exit early if a PRIMARY arrives.

        Arguments
        ---------
        msg : IKRequestMsg
            The IK request to solve.
        """
        with self._solve_lock:
            self._abort_event.clear()

            n = len(msg.needs_ik)
            q_solutions = []
            success = True
            q_prev = None

            for i in range(n):
                if (msg.request_type
                        == IKRequestMsg.REQUEST_PRECOMPUTE
                        and self._abort_event.is_set()):
                    self.logger.info(
                        f"Aborted precompute {msg.request_id} "
                        f"at waypoint {i}/{n}"
                    )
                    return

                if msg.needs_ik[i]:
                    p = np.array(
                        msg.positions[i * 3:(i + 1) * 3]
                    )
                    if USE_ERROR_MAP:
                        p = self.apply_offsets(p)
                    tilt = msg.tilts[i]
                    roll = msg.rolls[i]
                    gripper_open = msg.gripper_open[i]

                    state = ManipulatorState(
                        p=p,
                        o=np.array([tilt, roll]),
                        gripper_open=gripper_open,
                    )
                    q, _ = self.block_manipulator.ikin(
                        state, q_seed=q_prev,
                        visualize_elbow_down=True,
                    )
                    if q is None:
                        self.logger.error(
                            f"IK failed for waypoint {i}"
                        )
                        success = False
                        q_solutions.extend([0.0] * NUM_DOFS)
                        q_prev = None
                    else:
                        q_solutions.extend(q.tolist())
                        q_prev = q
                else:
                    q_preset = msg.q_preset[
                        i * NUM_DOFS:(i + 1) * NUM_DOFS
                    ]
                    q_solutions.extend(q_preset)
                    q_prev = np.array(q_preset)

            response = IKResponseMsg()
            response.header.stamp = (
                self.get_clock().now().to_msg()
            )
            response.request_id = msg.request_id
            response.request_type = msg.request_type
            response.q_solutions = q_solutions
            response.success = success
            self.pub_response.publish(response)

            self.logger.debug(
                f"[PUB ik_response] id={msg.request_id} "
                f"success={success}"
            )


# ── Entry Point ──────────────────────────────────────────────────────

def main(args=None):
    """Start the IK solver node."""
    rclpy.init(args=args)
    node = IKSolverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

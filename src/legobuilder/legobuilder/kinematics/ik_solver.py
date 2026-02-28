"""
IK Solver node for legobuilder.
Runs in a separate process so that IK computation does not block
the brain's ROS executor (which would starve perception callbacks).
"""

import threading
import csv
import rclpy
import numpy as np
from rclpy.node import Node
from std_msgs.msg import Bool

from legobuilder_interfaces.msg import IKRequestMsg, IKResponseMsg

from legobuilder.kinematics.kinematic_chain import KinematicChain
from legobuilder.kinematics.block_manipulator import BlockManipulator, ManipulatorState
from legobuilder.config import (
    JOINT_NAMES,
    HEARTBEAT_RATE,
    NUM_DOFS,
    USE_ERROR_MAP
)


class IKSolverNode(Node):
    def __init__(self):
        super().__init__('ik_solver')
        self.logger = self.get_logger()

        # Build our own kinematic chain from the URDF (no camera chain needed for IK)
        tip_chain = KinematicChain(self, "world", "tip", JOINT_NAMES)
        self.block_manipulator = BlockManipulator(tip_chain)

        # IK request / response
        self.sub_request = self.create_subscription(
            IKRequestMsg, 'brain/ik_request', self.recv_ik_request, 10)
        self.pub_response = self.create_publisher(
            IKResponseMsg, 'ik_solver/ik_response', 10)

        # Preemption support: abort flag + serialization lock
        self._abort_event = threading.Event()
        self._solve_lock = threading.Lock()

        # Heartbeat
        self.pub_heartbeat = self.create_publisher(Bool, 'ik_solver/heartbeat', 10)
        self.create_timer(1.0 / HEARTBEAT_RATE, self._heartbeat_tick)

        self.logger.info("IK Solver node initialized and running...")


        self.offsets = {}
        if USE_ERROR_MAP:
            self.get_offsets()

    def get_offsets(self):
        with open('src/legobuilder/legobuilder/kinematics/offsets.csv', 'r') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i == 0:
                    continue
                x, y, placed_x, placed_y = map(float, row)
                offset_x = x - placed_x
                offset_y = y - placed_y
                self.offsets[(x, y)] = (offset_x, offset_y)

    def apply_offsets(self, p):
        """
        Applies a weighted average of known offsets to the input position p.
        """
        x, y, _ = p
        # Get distances between the point and all known offsets
        distances = {}
        sum_weights = 0
        for (ox, oy), (offset_x, offset_y) in self.offsets.items():
            dist = np.sqrt((x - ox) ** 2 + (y - oy) ** 2)
            distances[(ox, oy)] = dist
            sum_weights += 1/dist
        
        x_adj = x.copy()
        y_adj = y.copy()
        for (ox, oy), dist in distances.items():
            weight = 1/dist / sum_weights if sum_weights > 0 else 0
            offset_x, offset_y = self.offsets[(ox, oy)]
            x_adj += weight * offset_x
            y_adj += weight * offset_y
        return np.array([x_adj, y_adj, p[2]])
                

    def _heartbeat_tick(self):
        self.pub_heartbeat.publish(Bool(data=True))

    def recv_ik_request(self, msg: IKRequestMsg):
        req_type_str = "PRIMARY" if msg.request_type == IKRequestMsg.REQUEST_PRIMARY else "PRECOMPUTE"
        self.logger.debug(
            f"[RECV ik_request] id={msg.request_id} type={req_type_str} waypoints={len(msg.needs_ik)}"
        )

        # If this is a PRIMARY, signal any in-progress precompute to abort
        if msg.request_type == IKRequestMsg.REQUEST_PRIMARY:
            self._abort_event.set()

        # Solve in background thread — callback returns immediately
        threading.Thread(
            target=self._solve_ik, args=(msg,), daemon=True
        ).start()

    def _solve_ik(self, msg: IKRequestMsg):
        with self._solve_lock:
            self._abort_event.clear()

            n = len(msg.needs_ik)
            q_solutions = []
            success = True
            q_prev = None  # Chain seeds: each waypoint seeds from the previous solution

            for i in range(n):
                # Only precomputes can be aborted (PRIMARY never aborted)
                if (msg.request_type == IKRequestMsg.REQUEST_PRECOMPUTE
                        and self._abort_event.is_set()):
                    self.logger.info(
                        f"Aborted precompute {msg.request_id} at waypoint {i}/{n}"
                    )
                    return  # Don't publish response

                if msg.needs_ik[i]:
                    p = np.array(msg.positions[i * 3:(i + 1) * 3])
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
                    q, _ = self.block_manipulator.ikin(state, q_seed=q_prev, visualize_elbow_down=True)
                    if q is None:
                        self.logger.error(f"IK failed for waypoint {i}")
                        success = False
                        q_solutions.extend([0.0] * NUM_DOFS)
                        q_prev = None
                    else:
                        q_solutions.extend(q.tolist())
                        q_prev = q
                else:
                    # Use pre-specified joint angles
                    q_preset = msg.q_preset[i * NUM_DOFS:(i + 1) * NUM_DOFS]
                    q_solutions.extend(q_preset)
                    q_prev = np.array(q_preset)

            response = IKResponseMsg()
            response.header.stamp = self.get_clock().now().to_msg()
            response.request_id = msg.request_id
            response.request_type = msg.request_type
            response.q_solutions = q_solutions
            response.success = success
            self.pub_response.publish(response)

            self.logger.debug(
                f"[PUB ik_response] id={msg.request_id} success={success}"
            )


def main(args=None):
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

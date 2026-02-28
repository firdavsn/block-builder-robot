"""
IK Solver node for legobuilder.
Runs in a separate process so that IK computation does not block
the brain's ROS executor (which would starve perception callbacks).
"""

import threading

import rclpy
import numpy as np
from rclpy.node import Node
from std_msgs.msg import Bool

from legobuilder_interfaces.msg import IKRequestMsg, IKResponseMsg

from legobuilder.kinematics.block_manipulator import BlockManipulator, ManipulatorState
from legobuilder.config import (
    JOINT_NAMES,
    HEARTBEAT_RATE,
    NUM_DOFS,
)


class IKSolverNode(Node):
    def __init__(self):
        super().__init__('ik_solver')
        self.logger = self.get_logger()

        # Build our own kinematic chain from the URDF
        self.block_manipulator = BlockManipulator(self, "world", "tip", JOINT_NAMES)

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

    def _heartbeat_tick(self):
        self.pub_heartbeat.publish(Bool(data=True))

    def recv_ik_request(self, msg: IKRequestMsg):
        req_type_str = "PRIMARY" if msg.request_type == IKRequestMsg.REQUEST_PRIMARY else "PRECOMPUTE"
        self.logger.info(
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
                    tilt = msg.tilts[i]
                    roll = msg.rolls[i]
                    gripper_open = msg.gripper_open[i]

                    state = ManipulatorState(
                        p=p,
                        o=np.array([tilt, roll]),
                        gripper_open=gripper_open,
                    )
                    try:
                        q, _ = self.block_manipulator.ikin(state)
                        q_solutions.extend(q.tolist())
                    except Exception as e:
                        self.logger.error(f"IK failed for waypoint {i}: {e}")
                        success = False
                        q_solutions.extend([0.0] * NUM_DOFS)
                else:
                    # Use pre-specified joint angles
                    q_solutions.extend(msg.q_preset[i * NUM_DOFS:(i + 1) * NUM_DOFS])

            response = IKResponseMsg()
            response.header.stamp = self.get_clock().now().to_msg()
            response.request_id = msg.request_id
            response.request_type = msg.request_type
            response.q_solutions = q_solutions
            response.success = success
            self.pub_response.publish(response)

            self.logger.info(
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

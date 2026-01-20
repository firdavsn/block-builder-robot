import numpy as np
from math import pi

#
#   Definitions
#
RATE = 100.0            # Hertz
Q_INIT = np.array([0.21, 0.03049, 0.0289])
Q_READY = np.array([pi/2, 0, pi/2])
JOINT_NAMES = ["base", "shoulder", "elbow"]
DURATION = 5.0 # seconds
OUTER_RADIUS = 0.73 # About base motor
INNER_RADIUS = 0.25
BASE_MOTOR_POS = np.array([0.5965, 0.035, 0.0378])

TAU_DRIFT = np.array([0.1, 0.0, 0.13])  # Newton-meters

COLLISION_DETECTION = True
POSITION_ERROR_THRESHOLD = 0.1  # radians
VELOCITY_ERROR_THRESHOLD = 0.7  # radians/sec
EFFORT_ERROR_THRESHOLD = 1.5    # Newton-meters
COLLISION_WAIT_DURATION = 1.0    # seconds

TEST_GRAVITY = False
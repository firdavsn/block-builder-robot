import numpy as np
from math import pi

#
#   Definitions
#
RATE = 100.0            # Hertz
Q_INIT = np.array([0.20, 0.03049, 0.0289])
Q_READY = np.array([pi/2, 0, pi/2])
JOINT_NAMES = ["base", "shoulder", "elbow"]
DURATION = 3.0 # seconds
OUTER_RADIUS = 0.73 # About base motor
INNER_RADIUS = 0.25
BASE_MOTOR_POS = np.array([0.5965, 0.035, 0.0378])

TAU_DRIFT = np.array([0.1, 0.0, 0.13])  # Newton-meters

POSITION_ERROR_THRESHOLD = 0.1  # radians
VELOCITY_ERROR_THRESHOLD = 0.7  # radians/sec
EFFORT_ERROR_THRESHOLD = 2.0    # Newton-meters


TEST_GRAVITY = True
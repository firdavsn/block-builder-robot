"""
Unified configuration for the legobuilder package.
All config settings consolidated from brain, vision, and kinematics modules.
"""

import numpy as np
from math import pi
from legobuilder.vision.schemas import ObjectType

# =============================================================================
# Node Rates
# =============================================================================
MANIPULATOR_RATE = 100.0  # Hz - control loop rate for manipulator
BRAIN_RATE = 5  # Hz - processing rate for brain node

# =============================================================================
# Heartbeat Settings (shared across all nodes)
# =============================================================================
HEARTBEAT_RATE = 1.0  # Hz
HEARTBEAT_TIMEOUT = 3.0  # seconds before considering a node offline

# =============================================================================
# Robot Configuration
# =============================================================================
JOINT_NAMES = ["base", "shoulder", "elbow"]
NUM_DOFS = 3
Q_READY = np.array([pi/2, 0, pi/2])  # Default ready position
LAMBDA = 20.0

# Workspace bounds (relative to base motor)
OUTER_RADIUS = 0.73  # meters
INNER_RADIUS = 0.25  # meters
BASE_MOTOR_POS = np.array([0.5565, 0.035, 0.0378])

# =============================================================================
# Trajectory Planning
# =============================================================================
DURATION = 4.0  # seconds - default trajectory duration
ARC_HEIGHT = 0.2  # meters
ARC_SPEED = 0.05  # m/s

# =============================================================================
# Collision Detection & Recovery
# =============================================================================
COLLISION_DETECTION = True
POSITION_ERROR_THRESHOLD = 1.0  # radians
VELOCITY_ERROR_THRESHOLD = 4.0  # radians/sec
EFFORT_ERROR_THRESHOLD = 3.0  # Newton-meters
COLLISION_WAIT_DURATION = 2.0  # seconds to wait after collision before moving

# =============================================================================
# Inverse Kinematics
# =============================================================================
IK_MAX_ITERATIONS = 10_000
IK_TOLERANCE = 1e-3
IK_SIM_DT = 0.05

# =============================================================================
# Object Dimensions
# =============================================================================
DISK_DIMS = {
    'radius': 0.02,
    'thickness': 0.0075
}
STRIP_DIMS = {
    'length': 0.112,
    'width': 0.025
}

# =============================================================================
# Vision / Detection Settings
# =============================================================================
# HSV color thresholds
MIN_H = 10
MAX_H = 25
MIN_S = 76
MAX_S = 255
MIN_V = 210
MAX_V = 255

HSV_LIMITS = {
    'orange': np.array([[10, 25], [76, 255], [210, 255]]),  # H, S, V; min, max
    'yellow': np.array([[25, 45], [76, 255], [210, 255]]),  # H, S, V; min, max
    'blue': np.array([[89, 131], [78, 255], [238, 255]]),  # H, S, V; min, max
    'green': np.array([[56, 108], [73, 255], [196, 229]])  # H, S, V; min, max
}

# ArUco marker positions for perspective transform
ARUCO_SETTINGS = {
    'tl': {  # top left
        'cnt_x': 0.14,
        'cnt_y': 0.7975,
    },
    'br': {  # bottom right
        'cnt_x': 0.987,
        'cnt_y': 0.108
    }
}
USE_MULTIPLE_PERSPECTIVES = True

# Pixel-to-world coordinate offset (x, y) in meters
PIXEL_TO_WORLD_OFFSET = (-0.01, 0.015)

# Image processing
ERODE_DILATE_ITERATIONS = 3

# Contour detection tolerances
CIRCLE_CONTOUR_TOLERANCE = 0.2  # lower = stricter
RECTANGLE_CONTOUR_TOLERANCE = 0.2  # lower = stricter

# =============================================================================
# Object Detection / Tracking
# =============================================================================
BUFFER_DURATION = 2.0  # seconds

CLUSTERING_SETTINGS = {
    ObjectType.DISK: {
        'eps': 0.04,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 2
    },
    ObjectType.STRIP: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 2
    }
}

STABILITY_THRESHOLDS = {
    ObjectType.DISK: {
        'position': 0.1,  # meters
        'quaternion': float('inf')  # N/A for disks
    },
    ObjectType.STRIP: {
        'position': float('inf'),  # meters
        'quaternion': float('inf')  # unitless
    }
}

# Presence/absence duration thresholds
PRESENCE_DURATION_THRESHOLD = 0.2  # seconds
ABSENCE_DURATION_TOLERANCE = 0.3  # seconds

# Moving average smoothing window
SMOOTHING_WINDOW_DURATION = 0.2  # seconds

# =============================================================================
# Debug / Testing
# =============================================================================
TEST_GRAVITY = False

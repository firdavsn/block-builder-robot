"""
Unified configuration for the legobuilder package.
All config settings consolidated from brain, vision, and kinematics modules.
"""

import numpy as np
from math import pi
from legobuilder.schemas import ObjectType, Color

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
# Gripper
# =============================================================================
# Gripper conversion (motor radians <-> URDF prismatic meters)
# In the URDF, higher prismatic value = fingers closer together (closed)
GRIPPER_MOTOR_CLOSED_RAD   = -0.5
GRIPPER_MOTOR_OPEN_RAD     =  0.0
GRIPPER_PRISMATIC_CLOSED_M =  0.0489
GRIPPER_PRISMATIC_OPEN_M   =  0.0
GRIPPER_JOINT_INDEX = JOINT_NAMES.index("gripper")  # 5

# =============================================================================
# Robot Configuration
# =============================================================================
JOINT_NAMES_3DOF = ["base", "shoulder", "elbow"]
Q_READY_3DOF = np.array([pi/2, 0, pi/2])

MOTOR_NAMES = ['4.5', '8.6', '4.4', '4.3', '4.1', '4.2']
JOINT_NAMES = ["base", "shoulder", "elbow", "wrist_tilt", "wrist_roll", "gripper"]
NUM_DOFS = 6
Q_READY = np.array([0, 0, pi/2, 0, 0, GRIPPER_MOTOR_CLOSED_RAD]) # gripper closed (-0.5) or open (0)
LAMBDA = 20.0

# Workspace bounds (relative to base motor)
OUTER_RADIUS = 0.73  # meters
INNER_RADIUS = 0.25  # meters
BASE_MOTOR_POS = np.array([0.5565, 0.035, 0.0378])

# =============================================================================
# Trajectory Planning
# =============================================================================
DURATION = 6.0  # seconds - default trajectory duration
ARC_HEIGHT = 0.2  # meters
ARC_SPEED = 0.05  # m/s

# =============================================================================
# Collision Detection & Recovery
# =============================================================================
COLLISION_DETECTION = False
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
BLOCK_DIMS = {
    'thickness': 0.034036 # meters
}
DISK_DIMS = {
    'radius': 0.02,     # meters
    'thickness': 0.0075 # meters
}
STRIP_DIMS = {
    'length': 0.112,    # meters
    'width': 0.025      # meters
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

# Old (regular camera)
# HSV_LIMITS = {
#     'orange': np.array([[10, 25], [76, 255], [210, 255]]),  # H, S, V; min, max
#     'yellow': np.array([[25, 45], [76, 255], [210, 255]]),  # H, S, V; min, max
#     'blue': np.array([[89, 131], [78, 255], [238, 255]]),  # H, S, V; min, max
#     'green': np.array([[56, 108], [73, 255], [196, 229]])  # H, S, V; min, max
# }

# depth camera
HSV_LIMITS = {
    # Color.ORANGE: np.array([[4, 17], [49, 255], [165, 255]]),  # H, S, V; min, max
    Color.YELLOW: np.array([[22, 45], [70, 255], [82, 255]]),  # H, S, V; min, max
    Color.BLUE: np.array([[56, 115], [205, 255], [134, 255]]),  # H, S, V; min, max
    Color.GREEN: np.array([[54, 90], [92, 255], [59, 255]]),    # H, S, V; min, max
    # Color.RED: np.array([[0, 179], [176, 226], [132, 172]])      # H, S, V; min, max
}

# ArUco marker positions for perspective transform
ARUCO_SETTINGS = {
    # 'tl': {  # top left
    #     'cnt_x': 0.14,
    #     'cnt_y': 0.7975,
    # },
    'br': {  # bottom right
        'cnt_x': 0.987,
        'cnt_y': 0.108
    }
}
USE_MULTIPLE_PERSPECTIVES = True

# Pixel-to-world coordinate offset (x, y) in meters
PIXEL_TO_WORLD_OFFSET = (-0.02, -0.01)

# Image processing
ERODE_DILATE_ITERATIONS = 2

# Contour detection tolerances
CIRCLE_CONTOUR_TOLERANCE = 0.2  # lower = stricter
RECTANGLE_CONTOUR_TOLERANCE = 1.0  # lower = stricter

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
    },
    ObjectType.YELLOW_BLOCK: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7
    },
    ObjectType.BLUE_BLOCK: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7
    },
    ObjectType.GREEN_BLOCK: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7
    },
    ObjectType.RED_BLOCK: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7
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
    },
    ObjectType.YELLOW_BLOCK: {
        'position': 0.2,  # meters
        'quaternion': float('inf')  # unitless
    },
    ObjectType.BLUE_BLOCK: {
        'position': 0.2,  # meters
        'quaternion': float('inf')  # unitless
    },
    ObjectType.GREEN_BLOCK: {
        'position': 0.2,  # meters
        'quaternion': float('inf')  # unitless
    },
    ObjectType.RED_BLOCK: {
        'position': 0.2,  # meters
        'quaternion': float('inf')  # unitless
    }
}

# Presence/absence duration thresholds
PRESENCE_DURATION_THRESHOLD = 0.2  # seconds
ABSENCE_DURATION_TOLERANCE = 0.3  # seconds

# Moving average smoothing window
SMOOTHING_WINDOW_DURATION = 0.2  # seconds

# =============================================================================
# Gravity Compensation
# =============================================================================
STARTUP_GRAV_DURATION = 2.0 # seconds
TEST_GRAVITY = False
